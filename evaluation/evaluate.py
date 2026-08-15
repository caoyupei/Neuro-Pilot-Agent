"""
Neuro-Pilot 评估框架

评估维度：
1. 意图分类准确率
2. RAG 检索质量
3. 回答质量
4. 代码生成质量
"""
import sys
import os
import json
from pathlib import Path
from datetime import datetime

# 设置编码
sys.stdout.reconfigure(encoding='utf-8')

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")


class Evaluator:
    """Neuro-Pilot 评估器"""

    def __init__(self):
        self.test_data_dir = Path(__file__).parent / "test_data"
        self.results = {}

    def load_test_data(self, filename: str) -> list:
        """加载测试数据"""
        filepath = self.test_data_dir / filename
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    # ==================== 意图分类评估 ====================

    def evaluate_intent(self):
        """评估意图分类准确率"""
        print("\n" + "=" * 60)
        print("📊 评估意图分类")
        print("=" * 60)

        test_data = self.load_test_data("test_intent.json")

        # 导入 Agent
        from src.graph.agent import NeuroPilotAgent
        agent = NeuroPilotAgent(max_iterations=1)

        correct = 0
        total = len(test_data)
        details = []

        for i, case in enumerate(test_data, 1):
            query = case["query"]
            expected = case["expected"]

            # 运行 Agent
            result = agent.run(query)
            predicted = result.get("intent", "unknown")

            is_correct = predicted == expected
            if is_correct:
                correct += 1

            details.append({
                "query": query,
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
            })

            # 打印进度
            status = "✅" if is_correct else "❌"
            print(f"  [{i}/{total}] {status} {query[:30]}... → {predicted}")

        accuracy = correct / total * 100

        self.results["intent"] = {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "details": details,
        }

        print(f"\n准确率: {accuracy:.1f}% ({correct}/{total})")

    # ==================== RAG 检索评估 ====================

    def evaluate_retrieval(self):
        """评估 RAG 检索质量"""
        print("\n" + "=" * 60)
        print("📊 评估 RAG 检索质量")
        print("=" * 60)

        test_data = self.load_test_data("test_retrieval.json")

        # 导入检索器
        from src.tools.registry import create_default_registry
        registry = create_default_registry()
        retriever = registry.get("retriever")

        if not retriever:
            print("❌ 检索器未初始化")
            return

        recall_at_3_total = 0
        recall_at_5_total = 0
        total = len(test_data)

        for i, case in enumerate(test_data, 1):
            query = case["query"]
            keywords = case["relevant_keywords"]

            # 检索
            docs = retriever.retrieve(query, top_k=5)

            # 检查前 3 和前 5 是否包含相关关键词
            found_in_3 = False
            found_in_5 = False

            for j, doc in enumerate(docs):
                content = doc.page_content.lower()
                if any(kw.lower() in content for kw in keywords):
                    if j < 3:
                        found_in_3 = True
                    found_in_5 = True

            if found_in_3:
                recall_at_3_total += 1
            if found_in_5:
                recall_at_5_total += 1

            status_3 = "✅" if found_in_3 else "❌"
            status_5 = "✅" if found_in_5 else "❌"
            print(f"  [{i}/{total}] {query[:25]}... Recall@3:{status_3} Recall@5:{status_5}")

        recall_3 = recall_at_3_total / total * 100
        recall_5 = recall_at_5_total / total * 100

        self.results["retrieval"] = {
            "recall@3": recall_3,
            "recall@5": recall_5,
            "total": total,
        }

        print(f"\nRecall@3: {recall_3:.1f}%")
        print(f"Recall@5: {recall_5:.1f}%")

    # ==================== 回答质量评估 ====================

    def evaluate_qa(self):
        """评估回答质量（基于关键词匹配）"""
        print("\n" + "=" * 60)
        print("📊 评估回答质量")
        print("=" * 60)

        test_data = self.load_test_data("test_qa.json")

        from src.graph.agent import NeuroPilotAgent
        agent = NeuroPilotAgent(max_iterations=1)

        scores = []
        total = len(test_data)

        for i, case in enumerate(test_data, 1):
            query = case["query"]
            keywords = case["reference_keywords"]

            # 运行 Agent
            result = agent.run(query)
            answer = result.get("answer", "").lower()

            # 计算关键词覆盖率
            matched = sum(1 for kw in keywords if kw.lower() in answer)
            score = matched / len(keywords) * 5  # 转换为 1-5 分

            scores.append(score)

            status = "✅" if score >= 3 else "⚠️" if score >= 2 else "❌"
            print(f"  [{i}/{total}] {status} {query[:25]}... 得分: {score:.1f}/5")

        avg_score = sum(scores) / len(scores)

        self.results["qa"] = {
            "avg_score": avg_score,
            "total": total,
        }

        print(f"\n平均得分: {avg_score:.1f}/5.0")

    # ==================== 代码生成评估 ====================

    def _verify_code_ast(self, code: str, requirements: list[str]) -> bool:
        """基于 AST 抽象语法树与正则匹配校验代码需求"""
        if not code:
            return False
        import ast
        code_lower = code.lower()
        try:
            tree = ast.parse(code)
            identifiers = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    identifiers.add(node.id.lower())
                elif isinstance(node, ast.Attribute):
                    identifiers.add(node.attr.lower())
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        identifiers.add(alias.name.lower())
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        identifiers.add(node.module.lower())
                    for alias in node.names:
                        identifiers.add(alias.name.lower())

            for req in requirements:
                req_l = req.lower()
                if req_l not in code_lower and not any(req_l in ident for ident in identifiers):
                    return False
            return True
        except SyntaxError:
            return all(req.lower() in code_lower for req in requirements)

    def evaluate_code(self):
        """评估代码生成质量"""
        print("\n" + "=" * 60)
        print("📊 评估代码生成质量")
        print("=" * 60)

        test_data = self.load_test_data("test_code.json")

        from src.graph.agent import NeuroPilotAgent
        agent = NeuroPilotAgent(max_iterations=1)

        executable = 0
        meets_req = 0
        total = len(test_data)

        for i, case in enumerate(test_data, 1):
            task = case["task"]
            requirements = case["requirements"]

            # 运行 Agent
            result = agent.run(task)
            code = result.get("generated_code", "")

            # 基于 AST 与关键字校验需求
            req_met = self._verify_code_ast(code, requirements)

            # 检查是否可执行（简单检查语法）
            is_executable = False
            if code:
                try:
                    compile(code, "<string>", "exec")
                    is_executable = True
                except SyntaxError:
                    pass

            if is_executable:
                executable += 1
            if req_met:
                meets_req += 1

            status_exec = "✅" if is_executable else "❌"
            status_req = "✅" if req_met else "❌"
            print(f"  [{i}/{total}] {task[:25]}... 可执行:{status_exec} 满足需求:{status_req}")


        exec_rate = executable / total * 100
        req_rate = meets_req / total * 100

        self.results["code"] = {
            "executable_rate": exec_rate,
            "requirement_rate": req_rate,
            "total": total,
        }

        print(f"\n可执行率: {exec_rate:.1f}%")
        print(f"需求满足率: {req_rate:.1f}%")

    # ==================== 生成报告 ====================

    def generate_report(self) -> str:
        """生成评估报告"""
        report = []
        report.append("=" * 60)
        report.append("              Neuro-Pilot 评估报告")
        report.append(f"              评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        report.append("=" * 60)
        report.append("")

        # 意图分类
        if "intent" in self.results:
            r = self.results["intent"]
            report.append("📊 1. 意图分类评估")
            report.append(f"   测试样本: {r['total']} 条")
            report.append(f"   准确率: {r['accuracy']:.1f}% ({r['correct']}/{r['total']})")
            report.append("")

        # RAG 检索
        if "retrieval" in self.results:
            r = self.results["retrieval"]
            report.append("📊 2. RAG 检索评估")
            report.append(f"   测试样本: {r['total']} 条")
            report.append(f"   Recall@3: {r['recall@3']:.1f}%")
            report.append(f"   Recall@5: {r['recall@5']:.1f}%")
            report.append("")

        # 回答质量
        if "qa" in self.results:
            r = self.results["qa"]
            report.append("📊 3. 回答质量评估")
            report.append(f"   测试样本: {r['total']} 条")
            report.append(f"   平均得分: {r['avg_score']:.1f}/5.0")
            report.append("")

        # 代码生成
        if "code" in self.results:
            r = self.results["code"]
            report.append("📊 4. 代码生成评估")
            report.append(f"   测试样本: {r['total']} 个任务")
            report.append(f"   可执行率: {r['executable_rate']:.1f}%")
            report.append(f"   需求满足率: {r['requirement_rate']:.1f}%")
            report.append("")

        report.append("=" * 60)

        return "\n".join(report)

    def save_report(self, report: str):
        """保存评估报告"""
        report_dir = Path(__file__).parent
        report_file = report_dir / "evaluation_report.md"

        with open(report_file, "w", encoding="utf-8") as f:
            f.write(f"# Neuro-Pilot 评估报告\n\n")
            f.write(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
            f.write("```\n")
            f.write(report)
            f.write("\n```\n")

        print(f"\n📄 报告已保存: {report_file}")


def main():
    """主函数"""
    print("🧠 Neuro-Pilot 评估框架")
    print("=" * 60)

    evaluator = Evaluator()

    # 根据参数运行评估
    if len(sys.argv) > 1:
        mode = sys.argv[1].replace("--", "")
    else:
        mode = "all"

    if mode in ["all", "intent"]:
        evaluator.evaluate_intent()

    if mode in ["all", "retrieval"]:
        evaluator.evaluate_retrieval()

    if mode in ["all", "qa"]:
        evaluator.evaluate_qa()

    if mode in ["all", "code"]:
        evaluator.evaluate_code()

    # 生成报告
    report = evaluator.generate_report()
    print("\n" + report)

    # 保存报告
    evaluator.save_report(report)


if __name__ == "__main__":
    main()
