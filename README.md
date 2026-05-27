# Flexi-RAG

基于 LangGraph + ChromaDB + Streamlit 的灵活 RAG（检索增强生成）系统，支持多 Embedding 模型、多文档格式、自动向量库管理和 Web 交互界面。

## 快速开始

### 环境要求

- Python 3.10+
- 建议使用虚拟环境

### 安装依赖

```bash
pip install streamlit langchain langchain-community langchain-openai langchain-text-splitters python-dotenv openai chromadb tqdm pypdf pdfplumber unstructured
```

OCR 支持（可选）：
```bash
pip install pytesseract pdf2image
```

### 配置 API Key

在项目目录下创建 `.env` 文件：

```
DEEPSEEK_API_KEY=你的DeepSeek_API_Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

### 启动 WebUI

```bash
cd 到项目目录
streamlit run RAG_webui.py
```

浏览器打开 `http://localhost:8501`，按以下步骤使用：

1. 在左侧边栏配置文档目录、Embedding 模型
2. 将待检索文档放入 `file/` 目录
3. 点击 **"构建知识库"** 将文档向量化存入 ChromaDB
4. 点击 **"加载RAG系统"** 启动对话引擎
5. 在右侧对话区输入问题，开始 RAG 问答

关闭后重新启动会自动恢复上次的向量库和聊天记录。

## 项目结构

```
RAG/
├── RAG_webui.py            # Streamlit WebUI 入口
├── Flexi_RAG.py             # RAG 核心引擎（LangGraph 状态图）
├── indexing_pipeline.py     # 知识库构建流水线（编排层）
├── document_loader.py       # 文档加载模块（PDF/TXT/MD/DOCX）
├── splitter.py              # 文档分割与文本清洗
├── vector_store.py          # Embedding 工厂 + ChromaDB 向量库管理
├── cache_manager.py         # WebUI 会话缓存（配置/聊天记录持久化）
├── .env                     # API Key 配置（不入 git）
├── .gitignore               # Git 忽略规则
├── file/                    # 待索引文档目录（不入 git）
├── chroma_db/               # ChromaDB 持久化数据（不入 git）
└── cache/                   # WebUI 运行时缓存（不入 git）
```

## 各文件说明

### `RAG_webui.py` — 前端入口

基于 Streamlit 的 Web 交互界面。提供文档目录配置、Embedding 模型选择、知识库构建/加载、RAG 对话、聊天记录管理等功能。关闭后重启会自动恢复上次会话状态。

支持的 Embedding 模型：
- `bge-large-zh` / `bge-small-zh` — BGE 中文 Embedding（BAAI）
- `m3e-base` — 中英双语 Embedding（moka-ai）
- `openai-small` / `openai-large` — OpenAI Embedding

### `Flexi_RAG.py` — RAG 核心引擎

基于 LangGraph 构建的生成式 RAG 状态图，流水线包含以下节点：

```
Query Rewrite → Analyze → [Decompose] → Hybrid Retrieval → Evaluate → Generate → [Refine]
```

- **Query Rewrite**：将用户问题翻译、改写、扩展为多条检索友好的查询
- **Analyze**：评估问题复杂度（simple / medium / complex），简单问题直接检索
- **Decompose**：将复杂问题拆解为多个子问题
- **Hybrid Retrieval**：语义检索 + 关键词检索混合打分（短文本惩罚机制），返回 Top-K 去重文档
- **Evaluate**：评估检索结果质量，决定是否需要补充检索
- **Generate**：基于检索文档生成结构化答案，附带来源引用
- **Refine**：迭代优化，最多 3 轮

底层 LLM 使用 DeepSeek Chat API，通过 LangChain `BaseChatModel` 封装。

### `indexing_pipeline.py` — 知识库构建流水线

一键编排文档加载 → 切分 → 向量化 → 写入 ChromaDB 的完整流程。自动根据 Embedding 模型命名 Collection 和持久化目录。

| 步骤 | 操作 |
|------|------|
| STEP 1 | 调用 `document_loader` 加载目录下所有支持文档 |
| STEP 2 | 调用 `splitter` 自动识别文档类型并切分 |
| STEP 3 | 调用 `vector_store` 创建 ChromaDB 向量库 |
| STEP 4 | 返回构建统计（文档数 / chunk 数 / 向量数） |

### `document_loader.py` — 文档加载

智能文档加载器，支持多种格式和自动编码检测：

| 格式 | 解析方式 |
|------|----------|
| PDF | Unstructured → PDFPlumber → PyPDF 三级回退，可选 OCR |
| TXT | 自动编码检测（utf-8 / gbk / gb2312 / latin-1） |
| MD | Unstructured Markdown，失败回退为纯文本 |
| DOCX | Unstructured Word |

内置文档质量检查（最小内容长度、可读字符比例）和元数据增强（文件名、类型、页码、chunk 索引等）。

### `splitter.py` — 文档分割

基于 LangChain `RecursiveCharacterTextSplitter` 的智能分割器：

- **自动策略识别**：检测关键词（theorem/证明 → 学术文档，function/api → 技术文档）自动调整 chunk 参数
- **中英文混合分隔符**：支持章节/段落/句子级别的中文和英文分隔
- **后处理**：去除页码/页眉页脚、多空格合并、简单去重、空文本过滤
- 支持 `TokenTextSplitter`（cl100k_base）和 `RecursiveCharacterTextSplitter` 双模式

### `vector_store.py` — 向量数据库

Embedding 模型工厂 + ChromaDB 管理器：

- **EmbeddingFactory**：统一管理 BGE / M3E / OpenAI 三种 Embedding 的加载
- **VectorStoreManager**：封装 ChromaDB 的创建、加载、相似度搜索、统计、删除
- **自动命名**：根据 Embedding 模型自动生成 Collection 名称（如 `rag_bge_large_zh`）和持久化目录（如 `./chroma_db/bge-large-zh`）
- 支持分批写入和带相关度分数的检索

### `cache_manager.py` — 会话缓存

WebUI 配套的 JSON 文件缓存，支持：

- 保存/恢复 RAG 配置（Embedding 模型、向量库路径、Collection 名）
- 保存/恢复聊天记录
- 一键清空所有缓存

## 技术栈

| 组件 | 技术 |
|------|------|
| Web UI | Streamlit |
| LLM | DeepSeek Chat API |
| RAG 编排 | LangGraph (StateGraph) |
| 文档加载 | LangChain Community Loaders |
| 文本分割 | LangChain Text Splitters |
| 向量数据库 | ChromaDB |
| Embedding | BGE / M3E / OpenAI |
| OCR | Pytesseract + pdf2image |
