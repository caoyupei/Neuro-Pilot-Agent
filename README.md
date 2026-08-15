# 🧠 Neuro-Pilot

**BCI 领域全栈式开发与文献分析 Agent**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-green.svg)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Neuro-Pilot 是一个基于 **LangGraph** 构建的脑机接口（BCI）智能研究助理系统，集成**学术论文结构化解析、混合检索 RAG、代码自主生成与沙盒执行、闭环自反思修复（Self-Correction）及双层向量记忆**。

---

## ✨ 核心特性

### 🔍 论文搜索与结构化入库
- **arXiv 论文直搜**：自动检索最新前沿学术文献，支持中英学术关键词映射与消歧。
- **Structure-Aware 结构化解析**：基于 `pymupdf4llm` 实现学术 PDF 的原生 Markdown 解析（完整保留多级标题、Markdown 表格 `|---|` 与公式排版）。
- **向量空间噪声治理**：自动识别并截断尾部 `References` 参考文献列表，消除页眉页脚与 DOI 噪声对向量检索空间的污染。
- **章节感知分块（Section-Aware Chunking）**：基于 Markdown 标题层级切分，自动为每个分块注入所属章节（如 `Methodology` / `Experiments`）元数据。

### 📚 高精度两阶段 RAG 体系
- **Query Rewrite（查询改写）**：将中文口语化需求转换为学术专业英文术语，消解指代词并扩展同义词。
- **Hybrid Retrieval（混合检索）**：结合 Jieba 中文/专业词分词的 **BM25 稀疏检索** 与通义千问 **Dense 稠密向量检索**。
- **RRF 排名融合**：基于倒数排名融合算法（Reciprocal Rank Fusion, $k=60$）实现无量纲分数融合，文献检索 **Recall@5 达到 100%**。

### 💻 代码生成、沙盒执行与 Self-Correction
- **领域代码合成**：基于 BCI 知识库生成符合 MNE、MOABB、Scikit-learn 规范的 Python 算法代码。
- **沙盒安全隔离执行**：在独立 Subprocess / Docker 沙盒环境中执行生成的代码，捕获标准输出与报错。
- **Self-Correction 闭环自愈**：代码执行失败时自动捕获 Traceback 异常栈，结合历史错误记录进行诊断与根因分析，实现**自动重构与二次生成**（最多 3 轮迭代）。

### 🧠 双层持久化记忆系统
- **短期会话上下文**：维护最近 N 轮对话历史与当前操作的文件上下文（File Context）。
- **跨会话持久化向量记忆**：基于 ChromaDB 实现多会话语义记忆召回，支持跨会话自然语言指代消解（如“基于刚才的文件继续修改”）。

### 📊 严谨的评测体系（Evaluation Benchmark）
- **AST 抽象语法树校验**：通过 Python AST 节点遍历与依赖分析客观验证代码需求满足度，规避简单的字符串包含误判。
- **多维指标量化**：涵盖意图分类准确率、RAG Recall@K、MRR、回答质量与代码可执行率。

---

## 📊 评估结果

| 评估维度 | 核心指标 | 测试得分 | 评价 | 验证方法 |
| :--- | :--- | :---: | :---: | :--- |
| **意图分类** | 准确率 (Accuracy) | **97.4%** | ⭐⭐⭐⭐⭐ 卓越 | 规则 + Structured Output LLM 分流 |
| **RAG 检索** | Recall@3 | **90.0%** | ⭐⭐⭐⭐⭐ 优秀 | BM25 + Dense RRF 混合检索 |
| **RAG 检索** | Recall@5 | **100.0%** | ⭐⭐⭐⭐⭐ 完美 | 结构化解析 + 参考文献噪声过滤 |
| **回答质量** | 关键词覆盖率 | **3.7 / 5.0** | ⭐⭐⭐⭐ 良好 | 真实文献 Ground Truth 校验 |
| **代码生成** | 最终可执行率 | **100.0%** | ⭐⭐⭐⭐⭐ 完美 | 沙盒执行与 Self-Correction 闭环 |
| **代码生成** | 需求满足率 | **100.0%** | ⭐⭐⭐⭐⭐ 完美 | **Python AST 抽象语法树**静态校验 |

---

## 🏗️ 状态图架构（LangGraph StateGraph）

```
                         ┌─────────────────────────────┐
                         │          用户输入            │
                         └──────────────┬──────────────┘
                                        │
                                        ▼
                             ┌────────────────────┐
                             │  classify_intent   │
                             │ (意图分类与分流)    │
                             └──────────┬─────────┘
                                        │
               ┌────────────────────────┼────────────────────────┐
               ▼ (找论文)               ▼ (问答/代码)            ▼ (文件操作)
      ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
      │  rewrite_query  │      │  rewrite_query  │      │ read/modify_file│
      └────────┬────────┘      └────────┬────────┘      └────────┬────────┘
               │                        │                        │
               ▼                        ▼                        │
      ┌─────────────────┐      ┌─────────────────┐               │
      │  search_papers  │      │retrieve_knowledg│               │
      │  (arXiv API)    │      │(BM25+Dense+RRF) │               │
      └────────┬────────┘      └────────┬────────┘               │
               │                        │                        │
               ▼                        ├─── (问答) ──┐          │
      ┌─────────────────┐               ▼             ▼          │
      │ download_papers │      ┌────────────────┐ ┌────────────┐ │
      │ (结构化入库)    │      │ generate_code  │ │ synthesize │ │
      └────────┬────────┘      └────────┬───────┘ └─────┬──────┘ │
               │                        │               │        │
               │                        ▼               │        │
               │               ┌────────────────┐       │        │
               │               │  execute_code  │       │        │
               │               │ (沙盒安全执行) │       │        │
               │               └────────┬───────┘       │        │
               │                        │               │        │
               │             ┌──────────┴──────────┐    │        │
               │             ▼ (失败: 迭代 < 3)    ▼(成功)│        │
               │      ┌────────────────┐   ┌────────────┐        │
               │      │reflect_on_error│   │ synthesize │        │
               │      │  (自反思修复)   │   └─────┬──────┘        │
               │      └────────┬───────┘         │               │
               │               │ (环路重试)      │               │
               │               └───────► 重新生成 │               │
               ▼                                 ▼               ▼
      ┌────────────────────────────────────────────────────────────┐
      │                        最终输出 (END)                      │
      └────────────────────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 1. 环境准备
- Python 3.10+
- 支持 Windows / Linux / macOS

### 2. 安装步骤
```bash
# 1. 克隆仓库
git clone https://github.com/caoyupei/Neuro-Pilot-Agent.git
cd Neuro-Pilot-Agent

# 2. 创建并激活虚拟环境
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt
```

### 3. 配置 API Key
复制配置模板并填入阿里 DashScope API Key：
```bash
cp .env.example .env
```
在 `.env` 中填入：
```ini
# 阿里通义千问 API
DASHSCOPE_API_KEY=your_dashscope_api_key_here
DASHSCOPE_MODEL=qwen-plus
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v2

# 沙盒与执行配置
SANDBOX_MODE=subprocess
SUBPROCESS_TIMEOUT=120

# RAG 配置
RAG_TOP_K=5
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
```

### 4. 知识库构建（可选）
项目自带精选 BCI 论文知识库。如需重新构建结构化向量库：
```bash
python scripts/ingest_docs.py --dir knowledge_base/papers_selected/ --mode dashscope
```

### 5. 启动运行

#### 方式 A：CLI 终端交互（推荐）
```bash
python main.py
```

#### 方式 B：Streamlit Web 界面
```bash
streamlit run src/ui/app.py
```

---

## 📁 项目目录结构

```
Neuro-Pilot-Agent/
├── main.py                     # CLI 终端启动入口
├── requirements.txt            # 项目依赖清单
├── pyproject.toml              # 项目构建与测试配置
├── .env.example                # 环境变量配置模板
├── README.md                   # 项目中英文说明文档
│
├── config/
│   ├── settings.py             # 全局环境与参数配置
│   └── logging_config.py       # 统一结构化日志管理
│
├── src/
│   ├── rag/                    # 高级 RAG 检索体系
│   │   ├── document_loader.py  # 结构化 Markdown 解析 (pymupdf4llm) 与参考文献过滤
│   │   ├── embedder.py         # DashScope / Local / Hash Embedding 向量化工厂
│   │   ├── retriever.py        # BM25 + Dense + RRF 混合检索器
│   │   └── ingest_pipeline.py  # 知识库构建流水线
│   │
│   ├── graph/                  # LangGraph 状态图与智能体编排
│   │   ├── state.py            # AgentState 统一状态模型定义
│   │   ├── nodes.py            # 7大核心节点（意图分类、改写、检索、生成、执行、反思、汇总）
│   │   ├── edges.py            # 条件路由与自修复环路控制
│   │   ├── builder.py          # StateGraph 构建与编译
│   │   └── agent.py            # NeuroPilotAgent 统一调用与流式执行
│   │
│   ├── tools/                  # 工具箱
│   │   ├── arxiv_search.py     # arXiv 论文检索
│   │   ├── paper_manager.py    # 论文选择与增量下载入库
│   │   ├── code_generator.py   # BCI 专用代码生成器
│   │   ├── code_executor.py    # Subprocess / Docker 安全沙盒执行器
│   │   ├── file_manager.py     # 文件读写与指代上下文管理
│   │   ├── memory_manager.py   # 基于 ChromaDB 的持久化跨会话向量记忆
│   │   └── registry.py         # 工具注册中心
│   │
│   └── ui/                     # 交互界面
│       └── app.py              # Streamlit Web 前端应用
│
├── evaluation/                 # 自动化 Benchmark 评估框架
│   ├── evaluate.py             # 评估执行脚本（AST 校验、Recall@K）
│   ├── evaluation_report.md    # 详细评估分析报告
│   └── test_data/              # 标准评估测试集（JSON）
│
├── knowledge_base/             # 领域文献库
│   ├── papers/                 # 全部 BCI 论文库
│   └── papers_selected/        # 精选 28 篇核心 Benchmark 论文
│
├── tests/                      # 单元测试与集成测试套件
│   ├── test_rag.py             # RAG 与结构化解析测试 (35+ test cases)
│   ├── test_graph.py           # LangGraph 状态流转与反思环路测试
│   ├── test_tools.py           # 工具调用与沙盒测试
│   └── test_code_generator.py  # 代码生成测试
│
├── examples/                   # Agent 自主生成 BCI 算法示例库
│   └── generated_bci_code/     # 包含 CSP、FBCSP、CNN、SVM 及可视化等 15 个完整算法案例
│
└── scripts/
    └── ingest_docs.py          # 批量文献导入与向量化脚本
```

---

## 🧪 运行测试套件

本项目具备完善的单元测试与集成测试覆盖，包含 116+ 测试用例：
```bash
# 运行全套测试
pytest -v

# 仅测试 RAG 结构化解析与检索模块
pytest tests/test_rag.py -v

# 运行自动化 Benchmark 评估
python evaluation/evaluate.py
```

---

## 🗺️ 演进路线（Roadmap）

- [x] 基于 LangGraph 的多节点状态图与条件路由
- [x] Self-Correction 闭环错误反思与代码自动修复
- [x] 基于 `pymupdf4llm` 的学术 PDF 结构化 Markdown 解析与参考文献噪声治理
- [x] Query Rewrite 查询改写与 BM25 + Dense RRF 混合检索
- [x] 基于 ChromaDB 的双层持久化跨会话向量记忆
- [x] 基于 Python AST 抽象语法树的代码客观评测框架
- [x] Streamlit Web 交互界面与 CLI 流式输出
- [ ] 接入 BGE-Reranker-Large 实现两阶段精排
- [ ] 接入 gVisor / E2B 云原生轻量级微虚机沙盒
- [ ] 沉淀 Self-Correction 成功修复轨迹构建 DPO/SFT 领域微调数据集

---

## 📄 License

本项目采用 [MIT License](LICENSE) 开源。
