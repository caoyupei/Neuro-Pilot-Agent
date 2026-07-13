# 🧠 Neuro-Pilot

**BCI 领域全栈式开发与文献分析 Agent**

一个基于 LangGraph 的脑机接口研究助理，支持论文搜索、代码生成、文件操作、知识问答，具备向量记忆系统。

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
- 支持指代消解（"那个文件"、"继续修改"）

### ❓ 知识问答
- 基于 28 篇 BCI 核心论文的 RAG 系统
- 语义检索最相关的 5 个文档块
- 基于真实文献生成回答，减少幻觉

### 🧠 向量记忆系统
- 基于 ChromaDB 的持久化记忆
- 支持语义相似度检索
- 跨会话记忆保留
- 关机后记忆不丢失

---

## 📊 评估结果

| 维度 | 指标 | 得分 | 评价 |
|------|------|------|------|
| **意图分类** | 准确率 | 97.4% | ⭐⭐⭐⭐⭐ 优秀 |
| **RAG 检索** | Recall@3 | 90.0% | ⭐⭐⭐⭐⭐ 优秀 |
| **RAG 检索** | Recall@5 | 100.0% | ⭐⭐⭐⭐⭐ 完美 |
| **回答质量** | 平均得分 | 3.2/5.0 | ⭐⭐⭐ 中等 |
| **代码生成** | 可执行率 | 100.0% | ⭐⭐⭐⭐⭐ 完美 |
| **代码生成** | 需求满足率 | 62.5% | ⭐⭐⭐ 需改进 |

---

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- Windows / macOS / Linux
- 网络连接（用于 API 调用）

### 2. 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/your-username/Neuro-Pilot-Agent.git
cd Neuro-Pilot-Agent

# 2. 创建虚拟环境
python -m venv .venv

# Windows 激活
.venv\Scripts\activate

# macOS/Linux 激活
source .venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt
```

### 3. 配置 API

```bash
# 复制配置模板
cp .env.example .env

# 编辑 .env 文件，填入你的 API Key
```

需要配置的 API：

| API | 用途 | 获取方式 |
|-----|------|----------|
| **DashScope** | Embedding + LLM | [阿里云 DashScope](https://dashscope.console.aliyun.com/) |

`.env` 文件内容：
```bash
# 阿里通义千问 API（必需）
DASHSCOPE_API_KEY=your-api-key-here
DASHSCOPE_MODEL=qwen-plus
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v2

# 代码沙盒配置
SANDBOX_MODE=subprocess
SUBPROCESS_TIMEOUT=120

# RAG 配置
RAG_TOP_K=5
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
```

### 4. 构建知识库（可选）

项目自带 28 篇 BCI 论文的知识库。如需重建：

```bash
# 将论文 PDF 放入 knowledge_base/papers_selected/
python scripts/ingest_docs.py dashscope
```

### 5. 运行

```bash
python main.py
```

---

## 📖 使用示例

### 搜索论文

```
👤 你: 帮我找最新的 EEG 运动想象论文

🤖 Agent: [📚 论文搜索]
## 搜索结果

1. Transfer Learning for Motor Imagery...
   作者: Guetschel, Tangermann
   摘要: ...

2. EEG Conformer: Convolutional Transformer...
   作者: Song 等
   摘要: ...

请选择要下载的论文（输入编号，如 1,3 或 all 或 0 跳过）:

👤 你: 1,2

🤖 Agent: ✅ 成功下载并入库 2 篇论文
```

### 生成代码

```
👤 你: 写一个基于 CSP 的运动想象分类代码

🤖 Agent: [💻 代码生成]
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
👤 你: 解释 CSP 空间滤波的原理

🤖 Agent: [❓ 知识问答]

CSP（Common Spatial Pattern）空间滤波是一种用于脑电信号（EEG）分类的
监督式空间滤波方法，其原理是通过寻找一组空间投影方向，使得两类任务的
信号在投影后的方差比最大化...
```

### 记忆功能

```
👤 你: 解释 CSP 的原理
🤖 Agent: CSP 是一种空间滤波方法...

👤 你: 那 FBCSP 呢？
🤖 Agent: FBCSP 是 CSP 的扩展，在多个频带上应用...
# ✅ 记住之前的对话

👤 你: 写一个使用这个方法的代码
🤖 Agent: [生成 FBCSP 代码]
# ✅ 理解"这个方法"是指 FBCSP
```

---

## 🏗️ 项目架构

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
    ┌────────────────────┼────────────────────┐
    ▼                    ▼                    ▼
┌─────────┐        ┌──────────┐        ┌──────────┐
│找论文   │        │生成代码  │        │问答/文件 │
└────┬────┘        └────┬─────┘        └────┬─────┘
     │                  │                   │
     ▼                  ▼                   ▼
┌─────────┐        ┌──────────┐        ┌──────────┐
│arXiv搜索│        │知识检索  │        │知识检索  │
└────┬────┘        └────┬─────┘        └────┬─────┘
     │                  │                   │
     ▼                  ▼                   ▼
┌─────────┐        ┌──────────┐        ┌──────────┐
│用户选择 │        │代码生成  │        │LLM回答   │
└────┬────┘        └────┬─────┘        └──────────┘
     │                  │
     ▼                  ▼
┌─────────┐        ┌──────────┐
│下载入库 │        │代码执行  │
└─────────┘        └────┬─────┘
                        │
                   ┌────┴────┐
                   ▼         ▼
             ┌─────────┐ ┌─────────┐
             │成功     │ │失败     │
             └────┬────┘ └────┬────┘
                  │          │
                  ▼          ▼
             ┌─────────┐ ┌─────────┐
             │显示结果 │ │反思修复 │
             └─────────┘ └────┬────┘
                              │
                              ▼
                        ┌──────────┐
                        │重新生成  │
                        └──────────┘
```

---

## 📁 项目结构

```
Neuro-Pilot-Agent/
├── main.py                  # CLI 入口 ⭐
├── requirements.txt         # 依赖列表
├── .env.example             # 配置模板
├── README.md                # 项目说明
│
├── config/
│   └── settings.py          # 全局配置
│
├── src/
│   ├── rag/                 # RAG 模块
│   │   ├── document_loader.py   # 文档加载与分块
│   │   ├── embedder.py          # Embedding 模型
│   │   ├── retriever.py         # 向量检索器
│   │   └── ingest_pipeline.py   # 入库流水线
│   │
│   ├── tools/               # 工具模块
│   │   ├── arxiv_search.py      # arXiv 搜索
│   │   ├── paper_manager.py     # 论文管理
│   │   ├── code_generator.py    # 代码生成
│   │   ├── code_executor.py     # 代码执行沙盒
│   │   ├── file_manager.py      # 文件操作
│   │   ├── memory_manager.py    # 向量记忆管理
│   │   └── registry.py          # 工具注册表
│   │
│   ├── graph/               # LangGraph 模块
│   │   ├── state.py             # 状态定义
│   │   ├── nodes.py             # 节点函数
│   │   ├── edges.py             # 条件路由
│   │   ├── builder.py           # 状态图构建
│   │   └── agent.py             # Agent 封装
│   │
│   └── ui/                  # Streamlit（备用）
│
├── evaluation/              # 评估框架
│   ├── test_data/           # 测试数据
│   ├── evaluate.py          # 评估脚本
│   └── evaluation_report.md # 评估报告
│
├── knowledge_base/
│   ├── papers/              # 全部论文
│   └── papers_selected/     # 精选论文（28 篇）
│
├── data/
│   ├── chroma_db/           # 知识库向量数据库
│   └── memory_db/           # 记忆向量数据库
│
└── scripts/
    └── ingest_docs.py       # 文档入库脚本
```

---

## 🔧 技术栈

| 组件 | 技术 | 用途 |
|------|------|------|
| **LLM 框架** | LangChain + LangGraph | Agent 编排、状态管理 |
| **向量数据库** | ChromaDB | 知识存储、记忆存储 |
| **Embedding** | DashScope text-embedding-v2 | 文本向量化（1536 维） |
| **LLM** | DashScope qwen-plus | 代码生成、问答、意图分类 |
| **论文搜索** | arXiv API | 搜索最新学术论文 |
| **代码沙盒** | subprocess | 安全执行用户代码 |
| **文件操作** | pathlib | 读取、写入、修改文件 |

---

## 🎯 核心机制

### 1. RAG（检索增强生成）

```
用户问题 → Embedding → 向量 → 与知识库相似度计算 → 返回相关文档 → LLM 生成回答
```

- 知识库包含 28 篇 BCI 核心论文
- 使用通义千问 text-embedding-v2 进行向量化
- 检索最相关的 5 个文档块作为上下文

### 2. LangGraph 状态图

- 7 个节点：意图分类、知识检索、论文搜索、代码生成、代码执行、错误反思、结果汇总
- 条件路由：根据意图动态选择执行路径
- 循环修复：代码执行失败 → 反思 → 重新生成 → 再次执行

### 3. 自我修复循环

```
代码生成 → 执行 → 失败 → 分析错误 → 重新生成 → 执行 → 成功
          ↑                    │
          └────────────────────┘
                 最多 3 次迭代
```

### 4. 向量记忆系统

```
对话历史 → Embedding → 向量 → 存入 ChromaDB
用户输入 → Embedding → 向量 → 检索相关历史 → 传给 LLM
```

- 持久化存储：关机后记忆不丢失
- 语义检索：找到语义相关的历史对话
- 跨会话：下次打开还能记住

---

## 📊 评估结果详解

### 意图分类（准确率 97.4%）

| 意图类型 | 测试数 | 正确数 | 准确率 |
|----------|--------|--------|--------|
| find_papers | 8 | 8 | 100% |
| code_generation | 8 | 8 | 100% |
| code_debug | 6 | 6 | 100% |
| file_read | 4 | 4 | 100% |
| file_modify | 4 | 3 | 75% |
| general_qa | 8 | 8 | 100% |

### RAG 检索（Recall@5 = 100%）

| 查询 | Recall@3 | Recall@5 |
|------|----------|----------|
| CSP空间滤波原理 | ✅ | ✅ |
| FBCSP滤波器组方法 | ✅ | ✅ |
| 深度学习EEG分类 | ✅ | ✅ |
| 运动想象脑电信号处理 | ✅ | ✅ |
| 迁移学习在BCI中的应用 | ✅ | ✅ |

### 代码生成（可执行率 100%）

| 任务 | 可执行 | 满足需求 |
|------|--------|----------|
| CSP分类代码 | ✅ | ❌ |
| EEG数据加载代码 | ✅ | ❌ |
| 数据预处理 | ✅ | ✅ |
| SVM分类器 | ✅ | ✅ |
| 交叉验证 | ✅ | ✅ |

---

## ❓ 常见问题

### Q: API Key 在哪里获取？

访问 [阿里云 DashScope](https://dashscope.console.aliyun.com/)，注册后在"API Key 管理"中创建。

### Q: 知识库可以更新吗？

可以！有两种方式：

1. **手动添加**：将 PDF 放入 `knowledge_base/papers_selected/`，然后运行：
   ```bash
   python scripts/ingest_docs.py dashscope
   ```

2. **自动添加**：在对话中搜索论文并选择下载

### Q: 代码执行超时怎么办？

修改 `.env` 文件中的 `SUBPROCESS_TIMEOUT` 值（单位：秒）：
```bash
SUBPROCESS_TIMEOUT=300  # 5 分钟
```

### Q: 记忆会丢失吗？

不会！记忆存储在 `data/memory_db/` 目录的 ChromaDB 中，关机后再打开仍然存在。

### Q: 如何清空记忆？

在对话中输入 `clear` 命令，或删除 `data/memory_db/` 目录。

---

## 🗺️ 发展路线

- [x] RAG 知识库系统
- [x] arXiv 论文搜索
- [x] 代码生成与执行
- [x] 自我修复循环
- [x] 文件操作
- [x] CLI 交互界面
- [x] 向量记忆系统
- [x] 评估框架
- [ ] Streamlit Web 界面
- [ ] Docker 部署
- [ ] Multi-Agent 协作
- [ ] 更多 BCI 数据集支持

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
