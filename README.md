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
- 生成的代码可保存到文件

### 📁 文件操作
- 读取现有代码文件
- 修改现有代码（基于 LLM）
- 列出目录文件
- 生成代码后提示保存

### ❓ 知识问答
- 基于 28 篇 BCI 核心论文的 RAG 系统
- 混合检索（BM25 + Dense Retrieval + RRF 融合）
- LLM 查询改写，提升检索质量
- 基于真实文献生成回答，减少幻觉

### 🔄 查询改写（Query Rewriting）
- LLM 自动将口语化查询改写为适合向量检索的形式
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
| **磁盘空间** | 约 2GB（含依赖和知识库） |

检查 Python 版本：
```bash
python --version
# 应输出 Python 3.10.x 或更高版本

# 如果显示 Python 3.9 或更低，请先安装 Python 3.10+
# 下载地址：https://www.python.org/downloads/
```

---

### 2. 下载项目

#### 方式 A：Git 克隆（推荐）

```bash
git clone https://github.com/your-username/Neuro-Pilot-Agent.git
cd Neuro-Pilot-Agent
```

#### 方式 B：下载 ZIP

1. 访问项目 GitHub 页面
2. 点击绿色的 **Code** 按钮
3. 选择 **Download ZIP**
4. 解压到本地目录
5. 打开终端，进入解压目录：
   ```bash
   cd Neuro-Pilot-Agent-main
   ```

---

### 3. 创建虚拟环境

虚拟环境的作用是隔离项目依赖，避免与其他 Python 项目冲突。

#### Windows（PowerShell）

```powershell
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境（PowerShell）
.\.venv\Scripts\Activate.ps1

# 如果提示"无法加载文件，因为在此系统上禁止运行脚本"，先执行：
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
# 然后重新执行 Activate.ps1
```

#### Windows（CMD）

```cmd
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境（CMD）
.venv\Scripts\activate.bat
```

#### macOS / Linux

```bash
# 创建虚拟环境
python3 -m venv .venv

# 激活虚拟环境
source .venv/bin/activate
```

激活成功后，终端提示符前面会出现 `(.venv)`：
```
(.venv) D:\Neuro-Pilot-Agent>
```

---

### 4. 安装依赖

```bash
# 确保虚拟环境已激活（提示符前面有 .venv）
pip install -r requirements.txt
```

安装过程约 2-5 分钟，取决于网络速度。如果遇到网络问题，可以使用国内镜像：

```bash
# 使用清华镜像（国内加速）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

### 5. 配置 API Key

项目使用阿里云 DashScope（通义千问）的 API，需要先获取 API Key。

#### 获取 API Key

1. 访问 [阿里云 DashScope 控制台](https://dashscope.console.aliyun.com/)
2. 注册/登录阿里云账号
3. 开通 DashScope 服务（免费额度）
4. 在左侧菜单点击 **API-KEY 管理**
5. 点击 **创建新的 API-KEY**
6. 复制生成的 API Key（格式：`sk-xxxxxxxxxxxx`）

#### 配置 .env 文件

```bash
# 方式 1：复制模板文件
cp .env.example .env

# 方式 2：手动创建（Windows PowerShell）
New-Item -Path .env -ItemType File
```

编辑 `.env` 文件，填入你的 API Key：

```bash
# ===== 必填：阿里通义千问 API =====
DASHSCOPE_API_KEY=sk-你的APIKey粘贴在这里
DASHSCOPE_MODEL=qwen-plus
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v2

# ===== 可选：代码沙盒配置 =====
SANDBOX_MODE=subprocess
SUBPROCESS_TIMEOUT=120

# ===== 可选：RAG 配置 =====
RAG_TOP_K=5
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
```

> ⚠️ **注意**：`.env` 文件包含敏感信息，不要提交到 Git。项目已配置 `.gitignore` 自动忽略。

---

### 6. 验证安装

```bash
# 检查依赖是否安装成功
python -c "import langchain; import langgraph; import chromadb; print('All dependencies OK!')"

# 检查配置是否正确
python -c "from config.settings import validate_config; errors = validate_config(); print('Config OK!' if not errors else f'Errors: {errors}')"
```

---

### 7. 运行程序

#### 方式 A：CLI 命令行（推荐新手）

```bash
python main.py
```

启动后会看到欢迎界面：
```
╔══════════════════════════════════════════════════════════════╗
║                    🧠 Neuro-Pilot                           ║
║          BCI 领域全栈式开发与文献分析 Agent                   ║
╚══════════════════════════════════════════════════════════════╝

📌 功能：
   • 搜索论文  - "search papers about motor imagery"
   • 生成代码  - "write a CSP classifier"
   • 知识问答  - "explain CSP spatial filtering"

📌 特性：
   ✨ 向量记忆 - 关机后记忆不丢失
   ✨ 语义检索 - 自动找到相关的历史对话
   ✨ 流式输出 - 实时显示处理进度

📌 命令：
   • quit/exit  - 退出程序
   • clear      - 清空当前会话记忆
   • stats      - 查看记忆统计
   • help       - 显示帮助信息

⏳ 正在初始化...
✅ 初始化完成！

👤 你:
```

#### 方式 B：Streamlit Web 界面

```bash
streamlit run src/ui/app.py
```

启动后会自动打开浏览器，访问 `http://localhost:8501`

#### 方式 C：Docker 部署

```bash
# 配置 .env 文件后
docker compose up -d

# 访问 http://localhost:8501
# 查看日志：docker compose logs -f app
```

---

### 8. 开始使用

#### 示例 1：搜索论文

```
👤 你: search papers about motor imagery classification

🤖 Agent:
   ⏳ 正在分析意图...        → find_papers
   ⏳ 正在搜索论文...        → arXiv API

## 搜索结果
1. Transfer Learning for Motor Imagery BCI...
2. EEG Conformer: Convolutional Transformer...

请选择要下载的论文（输入编号，如 1,3 或 all）:

👤 你: 1

🤖 Agent:
   ⏳ 正在下载论文...

✅ 成功下载并入库 1 篇论文
```

#### 示例 2：生成代码（自动保存）

```
👤 你: write a CSP classifier for motor imagery

🤖 Agent:
   ⏳ 正在分析意图...        → code_generation
   ⏳ 正在优化检索查询...    → "CSP Common Spatial Pattern motor imagery"
   ⏳ 正在检索知识库...      → 从 28 篇论文中找到相关内容
   ⏳ 正在生成代码...        → LLM 基于论文生成代码
   ⏳ 正在执行代码...        → 在沙盒中运行
   ⏳ 正在生成回答...

## 代码生成结果

```python
# CSP 分类器
import numpy as np
from mne.decoding import CSP
from sklearn.svm import SVC
...
```

💾 代码已保存: `csp_classifier.py`
✅ 执行成功（2.3s）
```

#### 示例 3：知识问答

```
👤 你: what is the difference between CSP and FBCSP

🤖 Agent:
   ⏳ 正在分析意图...        → general_qa
   ⏳ 正在优化检索查询...    → "CSP FBCSP filter bank difference"
   ⏳ 正在检索知识库...      → 找到相关文档
   ⏳ 正在生成回答...

CSP 使用固定频带（8-30Hz），而 FBCSP（Filter Bank CSP）将信号
分成多个子频带分别提取特征，能捕获更丰富的频域信息...
```

#### 示例 4：调试代码

```
👤 你: my code has a dimension mismatch error

🤖 Agent:
   ⏳ 正在分析意图...        → code_debug
   ⏳ 正在生成代码...        → 带错误反馈重新生成
   ⏳ 正在执行代码...        → 失败
   ⏳ 正在分析错误...        → 反思：矩阵维度不匹配
   ⏳ 正在生成代码...        → 第 2 次尝试
   ⏳ 正在执行代码...        → 成功 ✅
```

---

### 9. 常见问题

#### Q: 提示 "No module named 'xxx'" 怎么办？

```bash
# 确保虚拟环境已激活
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # macOS/Linux

# 重新安装依赖
pip install -r requirements.txt
```

#### Q: 提示 "API Key 未配置" 怎么办？

```bash
# 检查 .env 文件是否存在
cat .env  # macOS/Linux
type .env  # Windows

# 确认 DASHSCOPE_API_KEY 已正确填写
# 格式应为：sk-xxxxxxxxxxxxxxxx
```

#### Q: 提示 "Python 版本不满足要求" 怎么办？

```bash
# 检查当前 Python 版本
python --version

# 如果低于 3.10，需要安装新版本
# 下载地址：https://www.python.org/downloads/

# 安装后重新创建虚拟环境
rm -rf .venv  # 删除旧的虚拟环境
python -m venv .venv  # 重新创建
```

#### Q: 网络不好，安装依赖很慢怎么办？

```bash
# 使用国内镜像源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或者设置全局镜像
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

#### Q: 如何更新项目？

```bash
# 拉取最新代码
git pull

# 更新依赖
pip install -r requirements.txt
```

#### Q: 如何运行测试？

```bash
# 运行全部测试（113 个）
pytest tests/ -v

# 运行特定模块
pytest tests/test_graph.py -v

# 查看覆盖率
pytest tests/ --cov=src --cov-report=term-missing
```

---

## 📖 使用示例

### 搜索论文

```
👤 你: search papers about motor imagery

🤖 Agent:
   ⏳ 正在分析意图...
   ⏳ 正在搜索论文...

## 搜索结果

1. Transfer Learning for Motor Imagery...
   作者: Guetschel, Tangermann
   摘要: ...

2. EEG Conformer: Convolutional Transformer...
   作者: Song 等
   摘要: ...

请选择要下载的论文（输入编号，如 1,3 或 all 或 0 跳过）:

👤 你: 1,2

🤖 Agent:
   ⏳ 正在下载论文...

✅ 成功下载并入库 2 篇论文
```

### 生成代码

```
👤 你: write a CSP classifier

🤖 Agent:
   ⏳ 正在分析意图...
   ⏳ 正在优化检索查询...
   ⏳ 正在检索知识库...
   ⏳ 正在生成代码...
   ⏳ 正在执行代码...
   ⏳ 正在生成回答...

## 代码生成结果

```python
import mne
from mne.decoding import CSP
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
...
```

✅ 执行成功（2.3s）

────────────────────────────────
💾 是否保存代码到文件？(输入文件名或回车跳过): csp_classifier.py
✅ 文件已保存: D:\Neuro-Pilot-Agent\csp_classifier.py
```

### 知识问答

```
👤 你: explain the principle of CSP spatial filtering

🤖 Agent:
   ⏳ 正在分析意图...
   ⏳ 正在优化检索查询...
   ⏳ 正在检索知识库...
   ⏳ 正在生成回答...

CSP（Common Spatial Pattern）空间滤波是一种用于脑电信号（EEG）分类的
监督式空间滤波方法，其原理是通过寻找一组空间投影方向，使得两类任务的
信号在投影后的方差比最大化...
```

---

## 🏗️ 项目架构

### 状态图流程

```
┌─────────────────────────────────────────────────────────────────┐
│                        用户输入                                  │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │    意图分类          │
              │  (规则 + LLM)       │
              └──────────┬──────────┘
                         │
    ┌────────────────────┼────────────────────────────┐
    ▼                    ▼                            ▼
┌─────────┐        ┌──────────┐                ┌──────────┐
│找论文   │        │查询改写  │                │生成代码  │
└────┬────┘        └────┬─────┘                └────┬─────┘
     │                  │                           │
     ▼                  ▼                           ▼
┌─────────┐        ┌──────────┐                ┌──────────┐
│arXiv搜索│        │知识检索  │                │代码执行  │
└────┬────┘        │(混合检索)│                └────┬─────┘
     │             └────┬─────┘                     │
     ▼                  │                      ┌────┴────┐
┌─────────┐             ▼                      ▼         ▼
│用户选择 │        ┌──────────┐          ┌─────────┐ ┌─────────┐
└────┬────┘        │LLM回答   │          │成功     │ │失败     │
     │             └──────────┘          └────┬────┘ └────┬────┘
     ▼                                        │          │
┌─────────┐                              ┌─────────┐ ┌─────────┐
│下载入库 │                              │显示结果 │ │反思修复 │
└─────────┘                              └─────────┘ └────┬────┘
                                                          │
                                                          ▼
                                                    ┌──────────┐
                                                    │重新生成  │
                                                    └──────────┘
```

### 混合检索架构

```
用户查询
    │
    ├─── BM25 检索 ──→ 排名列表 A（关键词精确匹配）
    │        │
    │        │  score_bm25 = IDF(qi) * f(qi,d) * (k1+1)
    │        │                / (f(qi,d) + k1*(1-b+b*|d|/avgdl))
    │
    ├─── Dense 检索 ──→ 排名列表 B（语义理解）
    │        │
    │        │  score_dense = cosine_sim(query_vec, doc_vec)
    │
    └─── RRF 融合 ──→ 最终结果
             │
             │  score(d) = Σ 1/(k + rank_i(d))
             │  k=60（经验常数，原始论文推荐值）
             │
             ▼
     ┌──────────────┐
     │  Top-K 结果  │
     └──────────────┘

为什么需要混合检索？
- 纯 Dense 检索可能漏掉包含精确关键词的文档
- 纯 BM25 检索无法理解同义词（"EEG" 和 "脑电" 是不同词）
- 混合检索结合两者优势，通常比单一检索效果更好
```

### 查询改写流程

```
用户输入: "帮我看看 CSP 怎么用"
    │
    ▼
┌─────────────────────────────────────┐
│  LLM 查询改写                       │
│                                     │
│  规则：                              │
│  1. 消解指代词（"这个"→具体名词）    │
│  2. 添加同义词（"CSP"→"CSP Common   │
│     Spatial Pattern spatial filter"）│
│  3. 去除口语化（"帮我看看"→删除）    │
│  4. 保留核心语义                     │
└──────────────┬──────────────────────┘
               │
               ▼
改写结果: "CSP Common Spatial Pattern 使用方法 空间滤波"
    │
    ▼
向量检索（语义更清晰，检索效果更好）
```

---

## 📁 项目结构

```
Neuro-Pilot-Agent/
├── main.py                      # CLI 入口（支持流式输出）
├── requirements.txt             # 依赖列表
├── .env.example                 # 配置模板
├── README.md                    # 项目说明
├── Dockerfile                   # 应用 Docker 镜像（多阶段构建）
├── docker-compose.yml           # 一键部署：App + ChromaDB
├── .dockerignore                # Docker 构建排除
├── pyproject.toml               # 项目配置 + pytest 配置
│
├── config/
│   ├── __init__.py
│   └── settings.py              # 全局配置（环境变量驱动）
│
├── src/
│   ├── __init__.py
│   │
│   ├── rag/                     # RAG 模块
│   │   ├── __init__.py
│   │   ├── document_loader.py   # 文档加载与分块
│   │   ├── embedder.py          # Embedding 模型（DashScope/HuggingFace/Hash）
│   │   ├── retriever.py         # 向量检索器（Dense + Hybrid）
│   │   └── ingest_pipeline.py   # 入库流水线
│   │
│   ├── tools/                   # 工具模块
│   │   ├── __init__.py
│   │   ├── arxiv_search.py      # arXiv 搜索
│   │   ├── paper_manager.py     # 论文管理（搜索/下载/入库）
│   │   ├── code_generator.py    # 代码生成（正则提取代码块）
│   │   ├── code_executor.py     # 代码执行沙盒（Docker/subprocess）
│   │   ├── file_manager.py      # 文件操作
│   │   ├── memory_manager.py    # 向量记忆管理
│   │   └── registry.py          # 工具注册表
│   │
│   ├── graph/                   # LangGraph 模块
│   │   ├── __init__.py
│   │   ├── state.py             # 状态定义（AgentState）
│   │   ├── nodes.py             # 节点函数（意图分类/查询改写/检索/生成/执行/反思）
│   │   ├── edges.py             # 条件路由（意图路由/重试循环）
│   │   ├── builder.py           # 状态图构建
│   │   └── agent.py             # Agent 封装（run + stream）
│   │
│   ├── sandbox/                 # 代码沙盒
│   │   ├── __init__.py
│   │   ├── docker_sandbox.py    # Docker 沙盒
│   │   └── Dockerfile
│   │
│   └── ui/                      # Streamlit 界面
│       ├── __init__.py
│       └── app.py
│
├── knowledge_base/
│   ├── papers/                  # 全部论文（73 篇）
│   └── papers_selected/         # 精选论文（28 篇）
│
├── data/
│   └── chroma_db/               # 向量数据库
│
├── scripts/
│   ├── ingest_docs.py           # 文档入库脚本
│   └── evaluate_rag.py          # RAG 检索评估脚本
│
├── tests/                       # 测试目录（111 个测试用例）
│   ├── __init__.py
│   ├── conftest.py              # 共享 Mock Fixtures
│   ├── test_tools.py            # 工具模块测试
│   ├── test_graph.py            # LangGraph 节点与路由测试
│   ├── test_rag.py              # RAG 管道测试
│   ├── test_code_generator.py   # 代码生成与执行测试
│   ├── test_config.py           # 配置模块测试
│   └── fixtures/
│       └── bci_qa_testset.json  # BCI 领域 QA 评估测试集（15 用例）
│
└── .github/
    └── workflows/
        ├── ci.yml               # CI 工作流（lint + test + coverage）
        └── deploy.yml           # CD 工作流（Docker 构建 + 推送 + 安全扫描）
```

---

## 🔧 技术栈

| 组件 | 技术 | 用途 |
|------|------|------|
| **LLM 框架** | LangChain + LangGraph | Agent 编排、状态管理、流式输出 |
| **向量数据库** | ChromaDB | 知识存储、语义检索 |
| **Embedding** | DashScope text-embedding-v2 | 文本向量化（1536 维） |
| **LLM** | DashScope qwen-plus | 代码生成、问答、意图分类、查询改写 |
| **混合检索** | BM25 (rank_bm25) + Dense + RRF | 关键词匹配 + 语义理解 |
| **中文分词** | jieba | BM25 中文分词 |
| **论文搜索** | arXiv API | 搜索最新学术论文 |
| **代码沙盒** | Docker / subprocess | 安全执行用户代码 |
| **文件操作** | pathlib | 读取、写入、修改文件 |
| **前端** | Streamlit | Web 交互界面 |
| **CI/CD** | GitHub Actions | 自动化测试、Docker 构建、安全扫描 |
| **容器化** | Docker + Docker Compose | 应用部署、ChromaDB 编排 |

---

## 🎯 核心机制

### 1. 混合检索（Hybrid Retrieval）

```
用户查询 → 查询改写（LLM）→ BM25 检索 + Dense 检索 → RRF 融合 → Top-K 文档
```

- **BM25**：基于词频的经典检索，擅长精确关键词匹配
- **Dense**：基于向量的语义检索，擅长理解同义词和上下文
- **RRF**：`score(d) = Σ 1/(k + rank_i(d))`，k=60，融合两种检索的排名
- **查询改写**：LLM 将口语化查询改为适合检索的形式

### 2. LangGraph 状态图

- 11 个节点：意图分类、查询改写、知识检索、论文搜索、代码生成、代码执行、错误反思、结果汇总、文件读取、文件修改、论文下载
- 条件路由：根据意图动态选择执行路径
- 循环修复：代码执行失败 → 反思 → 重新生成 → 再次执行

### 3. 自我修复循环

```
代码生成 → 执行 → 失败 → 分析错误 → 重新生成 → 执行 → 成功
          ↑                    │
          └────────────────────┘
                 最多 3 次迭代
```

### 4. 流式输出

```python
# 传统方式（等待全部完成）
result = agent.run("write a CSP classifier")

# 流式方式（实时显示进度）
for event in agent.stream("write a CSP classifier"):
    print(f"[{event['node']}] {event['progress']}")
```

### 5. 向量记忆

- 对话历史持久化存储（ChromaDB）
- 文件上下文持久化存储
- 基于语义检索相关历史
- 跨会话记忆保留

---

## 🧪 测试

### 运行测试

```bash
# 运行全部测试
pytest tests/ -v

# 运行特定模块
pytest tests/test_graph.py -v
pytest tests/test_rag.py -v

# 查看覆盖率
pytest tests/ --cov=src --cov-report=term-missing

# 跳过需要网络的集成测试
pytest tests/ -m "not integration"
```

### 测试覆盖（111 个测试用例）

| 测试文件 | 测试数 | 覆盖内容 |
|----------|--------|----------|
| `test_graph.py` | 46 | 意图分类、查询改写、知识检索、代码生成/执行/反思、文件操作、条件路由 |
| `test_rag.py` | 30 | 文档加载/分块、Embedding、Dense 检索、混合检索、RRF 融合、评估指标 |
| `test_code_generator.py` | 20 | 代码提取（9 种格式）、代码生成、代码执行（成功/失败/超时） |
| `test_config.py` | 7 | 配置默认值、validate_config |
| `test_tools.py` | 5 | arXiv 搜索、代码执行 |
| `conftest.py` | — | 10 个共享 Mock Fixtures（MockLLM、mock_retriever、sample_state 等） |

### Mock 策略

```
测试隔离原则：
- LLM 调用 → MockLLM（返回固定响应，不消耗 API）
- Embedding → SimpleHashEmbedding（确定性，不需要网络）
- ChromaDB → MagicMock（不连真实数据库）
- 文件操作 → tmp_path（临时目录，测试后自动清理）
- 代码执行 → 真实 subprocess（测试沙盒逻辑）
```

---

## 📊 RAG 评估

### 评估指标

| 指标 | 定义 | 意义 |
|------|------|------|
| **Recall@k** | 前 k 个结果中是否命中相关文档 | 检索的"召回能力" |
| **MRR** | 第一个相关文档的排名倒数的均值 | 检索的"排序质量" |
| **Hit@k** | 是否命中（二值） | 检索的"可用性" |

### 运行评估

```bash
# 评估 Dense 检索
python scripts/evaluate_rag.py --mode dense --top-k 5

# 评估混合检索
python scripts/evaluate_rag.py --mode hybrid --top-k 5

# 输出示例：
# =======================================================
#            RAG Retrieval Evaluation Report
# =======================================================
#   Mode:     dense
#   Cases:    15
#   Top-K:    5
# -------------------------------------------------------
#   Recall@5: 0.733
#   MRR:      0.612
#   Hit@5:    0.867
# =======================================================
```

### 测试集（15 个 BCI 领域 QA 用例）

| 类别 | 难度 | 示例查询 |
|------|------|----------|
| feature_extraction | easy/hard | "CSP Common Spatial Pattern spatial filtering" |
| classification | easy | "motor imagery EEG classification methods" |
| preprocessing | easy/hard | "EEG signal preprocessing bandpass filter" |
| deep_learning | medium | "deep learning convolutional neural network EEG" |
| transfer_learning | medium | "transfer learning domain adaptation BCI" |
| paradigm | medium | "P300 speller brain-computer interface" |
| tools | easy | "MNE-Python EEG data analysis toolbox" |

---

## 🐳 Docker 部署

### 快速启动

```bash
# 1. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 DASHSCOPE_API_KEY

# 2. 一键启动
docker compose up -d

# 3. 访问应用
# Streamlit: http://localhost:8501
# ChromaDB:  http://localhost:8000
```

### Docker 架构

```
┌──────────────────────┐       ┌──────────────────┐
│  neuro-pilot-app     │──────▶│  neuro-pilot-chroma│
│  (Streamlit :8501)   │       │  (ChromaDB :8000)  │
│                      │       │                    │
│  volume:             │       │  volume:           │
│  - knowledge_base/   │       │  - chroma_data     │
│  - data/             │       │                    │
└──────────────────────┘       └──────────────────┘
```

### 常用命令

```bash
# 查看日志
docker compose logs -f app

# 停止服务
docker compose down

# 重新构建
docker compose up -d --build

# 进入容器
docker compose exec app bash
```

---

## 🔄 CI/CD

### GitHub Actions 工作流

#### CI（ci.yml）

```
push / PR → Lint (ruff) → Test (Python 3.10 + 3.11) → Coverage
                ↓ 失败则阻断
               ❌
```

- **Lint**：ruff check + ruff format（代码风格检查）
- **Test**：pytest --cov（多版本并行测试）
- **Coverage**：Codecov 覆盖率上报

#### CD（deploy.yml）

```
push main / v* 标签 → Docker Build → Push GHCR → Security Scan
```

- **Build**：多阶段 Docker 构建（builder + runtime）
- **Push**：推送到 GitHub Container Registry（GHCR）
- **Security**：Trivy 漏洞扫描

### 本地 CI 模拟

```bash
# 安装开发依赖
pip install ruff pytest pytest-cov

# 代码检查
ruff check src/ tests/
ruff format --check src/ tests/

# 运行测试
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 📊 项目统计

| 指标 | 数值 |
|------|------|
| 源代码文件 | 22 个 |
| 测试文件 | 6 个 |
| 测试用例 | 111 个 |
| 知识库论文 | 28 篇 |
| 文档块数 | 2453 个 |
| 向量维度 | 1536 维 |
| 支持意图 | 6 种 |
| LangGraph 节点 | 11 个 |
| QA 评估用例 | 15 个 |

---

## 🗺️ 发展路线

- [x] RAG 知识库系统
- [x] arXiv 论文搜索
- [x] 代码生成与执行
- [x] 自我修复循环
- [x] 文件操作
- [x] CLI 交互界面
- [x] 混合检索（BM25 + Dense + RRF）
- [x] 查询改写（Query Rewriting）
- [x] 流式输出（Streaming）
- [x] 向量记忆（持久化对话历史）
- [x] RAG 评估体系（Recall@k / MRR）
- [x] Docker 容器化部署
- [x] CI/CD 自动化（GitHub Actions）
- [x] 单元测试（111 个测试用例）
- [ ] Streamlit Web 界面优化
- [ ] 更多 BCI 数据集支持
- [ ] 模型微调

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
- [rank_bm25](https://github.com/dorianbrown/rank_bm25) - BM25 检索算法
- [jieba](https://github.com/fxsjy/jieba) - 中文分词
