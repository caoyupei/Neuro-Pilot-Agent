# 🧠 Neuro-Pilot

**BCI 领域全栈式开发与文献分析 Agent**

基于 LangGraph 的脑机接口研究助理，支持论文搜索、代码生成、文件操作、知识问答。

---

## ✨ 功能特性

### 🔍 论文搜索与管理
- 搜索 arXiv 最新论文
- 格式化展示论文列表（标题、作者、摘要）
- 用户选择要下载的论文
- 自动下载 PDF 并存入向量数据库

### 💻 代码生成与执行
- 基于知识库生成 BCI 相关 Python 代码
- 自动执行代码并捕获输出
- 错误分析与自动修复（最多 3 次迭代）
- 生成的代码自动保存到文件

### 📁 文件操作
- 读取现有代码文件
- 修改现有代码（基于 LLM）
- 列出目录文件
- 支持指代（"那个文件"、"继续修改"）

### ❓ 知识问答
- 基于用户自定义论文库的 RAG 系统
- 混合检索（BM25 + Dense Retrieval + RRF 融合）
- LLM 查询改写，提升检索质量
- 基于真实文献生成回答，减少幻觉

### 🔄 查询改写（Query Rewriting）
- LLM 自动将中文查询翻译为英文（arXiv 搜索效果更好）
- 消解指代词（"这个" → 具体名词）
- 添加同义词扩大召回（"脑电解码" → "EEG decoding BCI"）

### 📊 流式输出（Streaming）
- 基于 LangGraph `stream()` API 实现实时进度输出
- 每完成一个节点即时显示中间结果
- 支持 CLI 和 Streamlit 两种界面

---

## 🚀 快速开始

### 1. 环境要求

| 项目 | 要求 |
|------|------|
| **Python** | 3.10 或更高版本 |
| **操作系统** | Windows 10+ / macOS 12+ / Ubuntu 20.04+ |
| **网络** | 需要（用于 API 调用和论文下载） |

检查 Python 版本：
```bash
python --version
# 应输出 Python 3.10.x 或更高版本
```

### 2. 下载项目

```bash
git clone https://github.com/your-username/Neuro-Pilot-Agent.git
cd Neuro-Pilot-Agent
```

### 3. 创建虚拟环境

**Windows (PowerShell)：**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux：**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

激活成功后，终端提示符前面会出现 `(.venv)`。

### 4. 安装依赖

```bash
pip install -r requirements.txt
```

国内用户可以使用清华镜像加速：
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 5. 配置 API Key

1. 访问 [阿里云 DashScope 控制台](https://dashscope.console.aliyun.com/)
2. 注册/登录并开通服务
3. 创建 API Key
4. 配置 `.env` 文件：

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的 API Key
```

`.env` 文件内容：
```bash
DASHSCOPE_API_KEY=sk-你的APIKey
DASHSCOPE_MODEL=qwen-plus
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v2
```

### 6. 运行程序

**CLI 命令行：**
```bash
python main.py
```

**Streamlit Web 界面：**
```bash
streamlit run src/ui/app.py
```

**Docker 部署：**
```bash
docker compose up -d
# 访问 http://localhost:8501
```

---

## 📖 使用示例

### 搜索论文

```
👤 你: search papers about motor imagery

🤖 Agent:
   ⏳ 正在分析意图...
   ⏳ 正在优化检索查询...
   ⏳ 正在搜索论文...

## 搜索结果
1. Transfer Learning for Motor Imagery BCI...
2. EEG Conformer: Convolutional Transformer...

请选择要下载的论文（输入编号，如 1,3 或 all）:

👤 你: 1,2

✅ 成功下载并入库 2 篇论文
```

### 生成代码（自动保存）

```
👤 你: write a CSP classifier

🤖 Agent:
   ⏳ 正在分析意图...
   ⏳ 正在优化检索查询...
   ⏳ 正在检索知识库...
   ⏳ 正在生成代码...
   ⏳ 正在执行代码...

## 代码生成结果
💾 代码已保存: csp_classifier.py
✅ 执行成功（2.3s）
```

### 知识问答

```
👤 你: explain the principle of CSP spatial filtering

🤖 Agent:
   ⏳ 正在优化检索查询...
   ⏳ 正在检索知识库...
   ⏳ 正在生成回答...

CSP（Common Spatial Pattern）空间滤波是一种用于脑电信号分类的
监督式空间滤波方法...
```

---

## 🏗️ 项目架构

### 状态图流程

```
用户输入
    │
    ▼
┌─────────────┐
│  意图分类    │
│ (规则+LLM)  │
└──────┬──────┘
       │
  ┌────┼────┬──────────┐
  ▼    ▼    ▼          ▼
论文  查询  生成      文件
搜索  改写  代码      操作
  │    │    │          │
  │    ▼    ▼          │
  │  知识  执行        │
  │  检索  代码        │
  │    │    │          │
  │    │  ┌─┴─┐        │
  │    │  ▼   ▼        │
  │    │ 成功 失败      │
  │    │  │   │        │
  │    │  │   ▼        │
  │    │  │ 反思修复    │
  │    │  │   │        │
  │    │  │   ▼        │
  │    │  │ 重新生成    │
  ▼    ▼  ▼            ▼
┌─────────────────────────┐
│      汇总结果            │
└─────────────────────────┘
```

### 混合检索架构

```
用户查询
    │
    ├──→ BM25 检索 ──→ 排名列表 A（关键词匹配）
    │
    ├──→ Dense 检索 ──→ 排名列表 B（语义理解）
    │
    └──→ RRF 融合 ──→ 最终结果
              │
              │  score(d) = Σ 1/(k + rank_i(d))
              │  k=60
              ▼
        Top-K 结果
```

### 查询改写流程

```
用户输入: "帮我看看 CSP 怎么用"
    │
    ▼
LLM 查询改写
    │
    ▼
改写结果: "CSP Common Spatial Pattern usage spatial filtering"
    │
    ▼
向量检索（语义更清晰，效果更好）
```

---

## 📁 项目结构

```
Neuro-Pilot-Agent/
├── main.py                      # CLI 入口（流式输出）
├── requirements.txt             # 依赖列表
├── .env.example                 # 配置模板
├── README.md                    # 项目说明
├── Dockerfile                   # Docker 镜像（多阶段构建）
├── docker-compose.yml           # 一键部署：App + ChromaDB
│
├── config/
│   └── settings.py              # 全局配置
│
├── src/
│   ├── rag/                     # RAG 模块
│   │   ├── document_loader.py   # 文档加载与分块
│   │   ├── embedder.py          # Embedding 模型
│   │   ├── retriever.py         # 检索器（Dense + Hybrid）
│   │   └── ingest_pipeline.py   # 入库流水线
│   │
│   ├── tools/                   # 工具模块
│   │   ├── arxiv_search.py      # arXiv 搜索
│   │   ├── paper_manager.py     # 论文管理
│   │   ├── code_generator.py    # 代码生成
│   │   ├── code_executor.py     # 代码执行沙盒
│   │   ├── file_manager.py      # 文件操作
│   │   └── memory_manager.py    # 向量记忆
│   │
│   ├── graph/                   # LangGraph 模块
│   │   ├── state.py             # 状态定义
│   │   ├── nodes.py             # 节点函数
│   │   ├── edges.py             # 条件路由
│   │   ├── builder.py           # 图构建
│   │   └── agent.py             # Agent 封装
│   │
│   └── ui/
│       └── app.py               # Streamlit 界面
│
├── knowledge_base/
│   └── papers/                  # 论文 PDF（用户自定义）
│
├── scripts/
│   ├── ingest_docs.py           # 文档入库脚本
│   └── evaluate_rag.py          # RAG 评估脚本
│
├── tests/                       # 测试（113 个用例）
│   ├── conftest.py              # 共享 Fixtures
│   ├── test_graph.py            # LangGraph 测试
│   ├── test_rag.py              # RAG 测试
│   ├── test_code_generator.py   # 代码生成测试
│   └── fixtures/
│       └── bci_qa_testset.json  # QA 测试集
│
└── .github/
    └── workflows/
        ├── ci.yml               # CI（lint + test）
        └── deploy.yml           # CD（Docker 构建）
```

---

## 🔧 技术栈

| 组件 | 技术 | 用途 |
|------|------|------|
| **LLM 框架** | LangChain + LangGraph | Agent 编排、状态管理 |
| **向量数据库** | ChromaDB | 知识存储、语义检索 |
| **Embedding** | DashScope text-embedding-v2 | 文本向量化 |
| **LLM** | DashScope qwen-plus | 代码生成、问答、查询改写 |
| **混合检索** | BM25 + Dense + RRF | 关键词 + 语义检索 |
| **中文分词** | jieba | BM25 中文分词 |
| **论文搜索** | arXiv API | 搜索学术论文 |
| **代码沙盒** | Docker / subprocess | 安全执行代码 |
| **前端** | Streamlit | Web 界面 |
| **CI/CD** | GitHub Actions | 自动化测试、部署 |

---

## 📊 RAG 评估

### 评估指标

| 指标 | 定义 | 意义 |
|------|------|------|
| **Recall@k** | 前 k 个结果中是否命中 | 检索的召回能力 |
| **MRR** | 第一个相关文档的排名倒数 | 检索的排序质量 |
| **Hit@k** | 是否命中 | 检索的可用性 |

### 运行评估

```bash
# 评估 Dense 检索
python scripts/evaluate_rag.py --mode dense --top-k 5

# 评估混合检索
python scripts/evaluate_rag.py --mode hybrid --top-k 5
```

---

## 🧪 测试

```bash
# 运行全部测试（113 个）
pytest tests/ -v

# 查看覆盖率
pytest tests/ --cov=src --cov-report=term-missing
```

---

## 🐳 Docker 部署

```bash
# 配置 .env 文件后
docker compose up -d

# 访问 http://localhost:8501
# 查看日志：docker compose logs -f app
# 停止服务：docker compose down
```

---

## 🗺️ 发展路线

- [x] RAG 知识库系统
- [x] arXiv 论文搜索
- [x] 代码生成与执行
- [x] 自我修复循环
- [x] 文件操作
- [x] CLI 交互界面
- [x] 混合检索（BM25 + Dense + RRF）
- [x] 查询改写（中→英翻译）
- [x] 流式输出
- [x] 向量记忆
- [x] RAG 评估体系
- [x] Docker 容器化
- [x] CI/CD 自动化
- [x] 单元测试（113 个）

---

## 📄 License

MIT License

---

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain) - LLM 应用框架
- [LangGraph](https://github.com/langchain-ai/langgraph) - Agent 编排
- [ChromaDB](https://github.com/chroma-core/chroma) - 向量数据库
- [arXiv](https://arxiv.org/) - 学术论文搜索
- [DashScope](https://dashscope.aliyun.com/) - 通义千问 API
- [rank_bm25](https://github.com/dorianbrown/rank_bm25) - BM25 检索
- [jieba](https://github.com/fxsjy/jieba) - 中文分词
