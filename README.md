# 智能客服 RAG 系统

基于 **LangChain + LangGraph + Chroma + Streamlit** 构建的检索增强生成（RAG）智能客服系统。覆盖知识库管理（TXT 上传、MD5 去重、中文文本分割、向量化入库）与智能问答（向量检索、大模型流式生成、多会话持久记忆）完整链路。

- 对话模型：阿里云百炼 通义千问（DashScope OpenAI 兼容模式）
- 嵌入模型：硅基流动 SiliconFlow `BAAI/bge-m3`

## ✨ 功能特性

### 📚 知识库管理
- 📤 **网页上传入库**：Streamlit 页面上传 UTF-8 编码的 TXT 文档，一键写入向量库
- 🔁 **MD5 内容去重**：对上传内容计算 MD5 指纹并记录到 `md5.text`，重复内容自动跳过
- ✂️ **中文智能分割**：`RecursiveCharacterTextSplitter` 按中文标点与换行切分，`chunk_size=1000`、`chunk_overlap=100`，短文本（≤1000 字）不分割直接入库
- 🧠 **向量化存储**：`bge-m3` 嵌入，向量存入 Chroma（collection 名 `rag`，本地持久化 `./chroma_db`）
- 📝 **元数据管理**：每个文档块记录来源文件名、创建时间、操作人与内容 MD5，便于溯源与删除联动
- 🗂 **文档查看与删除**：上传页列出已入库文档（文本块数、入库时间），二次确认后删除，同步清理 MD5 去重记录，同一文档可重新上传

### 🤖 智能问答
- 🔍 **两阶段检索**：向量召回 10 条候选 → `bge-reranker-v2-m3` 交叉编码器重排序取 Top-2（可配置关闭，接口异常自动回退纯向量检索）；消融评测显示 Top-2 可回答率 79.2% → 100%
- 🧩 **LangGraph 流程编排**：`StateGraph` 编排"检索 → 组装上下文 → 大模型生成"，检索结果与消息统一存入图状态
- 💬 **流式聊天界面**：Streamlit 对话页，打字机式实时输出
- 🕘 **多会话持久记忆**：`SqliteSaver` 将对话状态持久化到 `checkpoints.sqlite`，按 `thread_id` 隔离；侧边栏支持**新建 / 切换 / 删除会话**，会话列表存于 `sessions.json`，重启后历史不丢失

## 🛠 技术栈

| 分类 | 技术 |
| ---- | ---- |
| 语言 | Python 3.10+（实测 3.14） |
| Web 界面 | Streamlit（上传页 + 聊天页） |
| 流程编排 | LangGraph `StateGraph` + `SqliteSaver`（SQLite 持久化记忆） |
| 框架 | LangChain（LCEL、`init_chat_model`、`OpenAIEmbeddings`） |
| 向量数据库 | Chroma（本地持久化 `./chroma_db`） |
| 嵌入模型 | SiliconFlow `BAAI/bge-m3` |
| 重排序模型 | SiliconFlow `BAAI/bge-reranker-v2-m3`（交叉编码器） |
| 对话模型 | 通义千问（DashScope OpenAI 兼容模式，流式输出） |
| 文本分割 | `RecursiveCharacterTextSplitter` |
| 去重机制 | `hashlib` MD5 + 本地记录文件 |

## 📂 项目结构

```
rag-customer-service/
├── app_file_uploader.py   # Streamlit 知识库上传页（知识入库入口）
├── app_qa.py              # Streamlit 智能客服聊天页（问答入口，含会话管理）
├── RAG.py                 # 核心：LangGraph 检索流程 + 流式生成 + SqliteSaver 记忆
├── knowledge_base.py      # 知识库服务：MD5 去重 + 文本分割 + 向量化入库
├── vector_stores.py       # 向量检索服务：封装 Chroma 检索器
├── config_data.py         # 全局配置（模型、分割、检索参数；密钥走环境变量）
├── data/                  # 示例客服知识文档（TXT）
│   ├── 尺码推荐.txt
│   ├── 洗涤养护.txt
│   └── 颜色选择.txt
├── eval/                  # 检索质量评测
│   ├── qa_dataset.json    # 自建 24 题评测集（含标准来源与答案要点）
│   ├── run_eval.py        # 消融评测脚本（chunk_size × top_k × rerank）
│   └── results/           # 评测结果（summary.csv / details.json / report.md）
├── requirements.txt       # 依赖清单
└── .gitignore
```

以下文件 / 目录为**运行时自动生成**，已被 `.gitignore` 排除，无需提交：

| 路径 | 说明 |
| ---- | ---- |
| `chroma_db/` | Chroma 向量库持久化目录（上传文档后生成） |
| `md5.text` | 已入库内容的 MD5 去重记录 |
| `checkpoints.sqlite`（及 `-shm` / `-wal`） | LangGraph 对话状态持久化数据库 |
| `sessions.json` | 聊天页会话列表 |

## 🚀 快速开始

### 1. 获取代码

```bash
git clone https://github.com/wuyongquan666/rag-customer-service.git
cd rag-customer-service
```

### 2. 环境准备（Python 3.10+，项目实测 3.14）

```bash
# 创建并激活虚拟环境
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置 API Key

密钥优先从环境变量读取（`config_data.py` 中不包含任何真实密钥），缺失时自动回退读取项目根目录的 `.env` 文件：

- `DASHSCOPE_API_KEY`：阿里云百炼 API Key（对话模型），在 [百炼控制台](https://bailian.console.aliyun.com/) 获取
- `SILICONFLOW_API_KEY`：硅基流动 API Key（嵌入模型），在 [SiliconFlow](https://cloud.siliconflow.cn/) 获取

```powershell
# Windows PowerShell（当前会话生效）
$env:DASHSCOPE_API_KEY = "sk-你的百炼密钥"
$env:SILICONFLOW_API_KEY = "sk-你的硅基流动密钥"
```

```bash
# Linux / macOS
export DASHSCOPE_API_KEY="sk-你的百炼密钥"
export SILICONFLOW_API_KEY="sk-你的硅基流动密钥"
```

也可以不用环境变量：在项目根目录创建 `.env` 文件（已被 `.gitignore` 排除，不会提交），写入：

```
DASHSCOPE_API_KEY=sk-你的百炼密钥
SILICONFLOW_API_KEY=sk-你的硅基流动密钥
```

注意两个 Key 的对应关系：**百炼 Key 用于对话模型，硅基流动 Key 用于嵌入与重排序模型**，填反会报 401。

### 4. 启动服务

**知识库更新页**（上传文档入库）：

```bash
streamlit run app_file_uploader.py
```

**智能客服问答页**（聊天问答 + 会话管理）：

```bash
streamlit run app_qa.py
```

浏览器访问 `http://localhost:8501`。**首次使用请先在上传页把 `data/` 下的 3 份示例文档上传入库**（克隆仓库后向量库为空），再打开问答页咨询。

### 5. 命令行测试（可选）

```bash
# 测试向量检索（需先完成知识入库）
python vector_stores.py

# 测试 RAG 问答链路
python RAG.py
```

## ⚙️ 配置说明（`config_data.py`）

| 配置项 | 默认值 | 说明 |
| ------ | ------ | ---- |
| `md5_path` | `md5.text` | MD5 去重记录文件路径 |
| `collection_name` | `rag` | Chroma 集合名 |
| `persist_directory` | `./chroma_db` | 向量库本地存储目录 |
| `chunk_size` / `chunk_overlap` | `1000` / `100` | 文本块大小与相邻块重叠长度 |
| `separators` | `["\n\n", "\n", "。", "！", "?"]` | 中文切分符号优先级 |
| `max_spliter_char_number` | `1000` | 超过该长度才分割的阈值 |
| `top_k` | `2` | 检索返回的文档数量 |
| `chat_model_name` | `qwen3.8-max` | 对话模型（DashScope 兼容模式） |
| `chat_api_key` | 环境变量 `DASHSCOPE_API_KEY` | 对话模型密钥 |
| `embedding_model_name` | `BAAI/bge-m3` | 嵌入模型（SiliconFlow） |
| `embedding_api_key` | 环境变量 `SILICONFLOW_API_KEY` | 嵌入模型密钥 |
| `use_rerank` | `True` | 是否启用重排序（关闭则退化为纯向量 Top-k） |
| `rerank_model_name` | `BAAI/bge-reranker-v2-m3` | 重排序模型（与嵌入共用 SiliconFlow Key） |
| `rerank_candidates` | `10` | 第一阶段向量召回候选数量 |

## 🧩 核心模块

### `knowledge_base.py` — 知识库服务（入库 / 管理）
- `get_string_md5` / `check_md5` / `save_md5` / `remove_md5`：内容级 MD5 去重与记录清理
- `KnowledgeBaseService.upload_by_str(data, filename)`：去重检查 → 文本分割 → 向量化写入 Chroma（携带 source / create_time / operator / md5 元数据）→ 记录 MD5
- `list_documents()`：按来源文件名聚合已入库文档（文本块数、入库时间）
- `delete_by_source(filename)`：删除指定文档的全部文本块，并同步移除对应 MD5 记录，支持删除后重新上传

### `vector_stores.py` — 检索服务（两阶段）
- `VectorStoreService(embedding)`：连接现有 Chroma 集合
- `get_retriever()`：默认返回 `RerankRetriever`——向量召回 `rerank_candidates` 条候选，经 SiliconFlow 交叉编码器重排序后取 `top_k`；重排序接口异常时自动回退纯向量 Top-k，`use_rerank=False` 可整体关闭
- `siliconflow_rerank(...)`：重排序 HTTP 封装（含限流/瞬时错误指数退避重试）

### `RAG.py` — RAG 问答核心
- `RagService`：初始化嵌入模型、Chroma 检索服务、流式对话模型与 `SqliteSaver`
- `_build_graph()`：LangGraph `StateGraph`，`retrieve` 节点召回文档写入状态 `context`，全程以 `thread_id` 持久化到 SQLite
- `chat_stream(user_query, thread_id)`：检索上下文 → 组装 Prompt（系统提示 + 上下文 + 历史消息）→ 流式生成回答 → 将完整回答写回图状态
- `get_state(thread_id)`：读取指定会话的历史消息，供界面渲染

### `app_file_uploader.py` — 知识上传与管理页
- 单 TXT 文件上传，展示文件名 / 格式 / 大小，`st.session_state` 复用服务实例
- 已入库文档管理：列表展示文档与块数，删除需二次确认，删除后同步清理 MD5 记录

### `app_qa.py` — 智能客服聊天页
- 侧边栏会话管理：新增 / 切换 / 删除会话（UUID 作为 `thread_id`，列表持久化到 `sessions.json`）
- 主区域渲染历史消息，`st.chat_input` 输入，流式实时展示回答

## 📚 示例知识

`data/` 目录含 3 份服装类客服文档：

- **尺码推荐.txt**：按身高体重推荐 S~XXL 码
- **洗涤养护.txt**：水温控制、洗涤剂选择、晾晒熨烫建议
- **颜色选择.txt**：主打色推荐、肤色搭配、场景穿搭建议

入库后可直接咨询，例如："我的体重是75kg，身高181cm，尺码推荐"、"毛衣如何保养"。

## 📊 检索质量评测（`eval/`）

自建 **24 题评测集**（每份文档 8 题，含口语化改写），对项目真实检索栈做消融实验：**chunk_size(200/500/1000) × top_k(1/2/3/5) × 重排序(bge-reranker-v2-m3 开/关)**。

指标：
- **Hit@k**：前 k 个召回块中包含标准答案所在文档的比例（文档级命中率）
- **Answerable@k**：前 k 个召回块覆盖全部答案要点的比例（可回答率，比命中更严格）
- **MRR@5**：正确来源文档的倒数排名均值（衡量排序质量）

运行方式（需 `SILICONFLOW_API_KEY`）：

```bash
python eval/run_eval.py               # 完整消融，结果写入 eval/results/
python eval/run_eval.py --no-rerank   # 仅向量检索（重排序模型按量计费）
python eval/run_eval.py --limit 3     # 冒烟测试
```

### 关键结果（24 题，完整表格见 `eval/results/report.md`）

| 配置 | Hit@1 | Hit@2 | Ans@2 | MRR@5 |
| ---- | ---- | ---- | ---- | ---- |
| 项目默认：chunk=1000, 向量检索 | 33.3% | 79.2% | 79.2% | 0.632 |
| chunk=1000 + 重排序 | **100%** | **100%** | **100%** | **1.000** |
| chunk=200, 向量检索 | 45.8% | 79.2% | 50.0% | 0.691 |
| chunk=200 + 重排序 | **100%** | **100%** | **100%** | **1.000** |

结论：

1. **重排序收益显著**：默认配置下 5/24 题的正确答案文档被排到第 3 位而漏召回（如"可以用漂白剂洗衣服吗"）；引入交叉编码器重排序后，Top-2 可回答率 **79.2% → 100%**，Hit@1 **33.3% → 100%**，MRR@5 **0.632 → 1.000**。重排序已集成进主检索链路（`config.use_rerank` 控制），集成后 5 道失败样例全部首位命中
2. **分块粒度存在精度–完整性权衡**：小分块（200）提升单块命中精度（Hit@1 45.8% vs 33.3%），但答案要点被切碎分散到多块，Top-2 可回答率反而降至 50%；重排序能同时消除该权衡
3. 本评测语料较小（3 份文档），k=3 即可覆盖全库，故绝对数值偏乐观；结论的参考价值在于**同一测试集下的相对比较**与失败模式分析

## ⚠️ 注意事项

- 未设置 API Key 环境变量时，嵌入与对话调用会失败
- 重排序模型按量计费（费用极低）；账户无余额或不想调用时，设 `config_data.py` 中 `use_rerank = False` 即退化为纯向量检索，接口异常时也会自动回退
- 上传内容需为 **UTF-8 编码**的 TXT 文件
- 删除 `chroma_db/` 即清空知识库；重新入库前请同步删除 `md5.text`，否则会被去重逻辑跳过
- 删除 `checkpoints.sqlite` 与 `sessions.json` 即清空全部对话记忆与会话列表
- **切勿将真实 API Key 写入代码并提交到仓库**

## 🗺 后续规划

- [ ] 支持 PDF / Word / Markdown 等更多文档格式
- [ ] 批量上传

## License

MIT © GLiHang