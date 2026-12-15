
"""
全局配置

API Key 优先从环境变量读取，缺失时回退读取项目根目录的 .env 文件（已被 gitignore，不会提交）：
    DASHSCOPE_API_KEY    阿里云百炼（通义千问）API Key —— 用于对话模型
    SILICONFLOW_API_KEY  硅基流动 API Key —— 用于嵌入与重排序模型
切勿将真实密钥硬编码在代码中并提交到仓库。
"""
import os
from pathlib import Path

# 项目根目录：运行时路径统一锚定于此，与启动目录无关
ROOT_DIR = Path(__file__).resolve().parent


def _load_env_file():
    """环境变量缺失时，从项目根目录 .env 回退读取（格式 KEY=VALUE，每行一条）。"""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and not os.getenv(key):
                os.environ[key] = value


_load_env_file()

md5_path = str(ROOT_DIR / "md5.text")

# Chroma
collection_name = "rag"
persist_directory = str(ROOT_DIR / "chroma_db")

# spliter
chunk_size = 1000
chunk_overlap = 100
separators = ["\n\n", "\n", "。", "！", "?"]
max_spliter_char_number = 1000          # 文本分割的阈值

# 检索访问匹配的文档数量
top_k = 2         

# 大模型（通义千问，DashScope OpenAI 兼容模式）
chat_model_name = "qwen3.8-max"
chat_api_key = os.getenv("DASHSCOPE_API_KEY", "")
chat_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 嵌入模型（SiliconFlow bge-m3）
embedding_model_name = "BAAI/bge-m3"
embedding_api_key = os.getenv("SILICONFLOW_API_KEY", "")
embedding_base_url = "https://api.siliconflow.cn/v1"

# 重排序（SiliconFlow 交叉编码器，与嵌入模型共用 Key；按量计费，可关闭）
use_rerank = True
rerank_model_name = "BAAI/bge-reranker-v2-m3"
rerank_candidates = 10          # 第一阶段向量召回的候选数量
rerank_base_url = "https://api.siliconflow.cn/v1"

# ---------------- Agent 模式（ReAct 工具调用） ----------------
checkpoint_path = str(ROOT_DIR / "checkpoints.sqlite")             # 经典模式会话记忆
agent_checkpoint_path = str(ROOT_DIR / "agent_checkpoints.sqlite")  # Agent 会话记忆（与经典模式独立）
rag_history_window = 12          # RAG 工具读取的历史消息条数（约 6 轮问答）
agent_recursion_limit = 40       # LangGraph 递归上限（约束单轮工具调用次数）
external_data_path = str(ROOT_DIR / "data" / "external" / "care_records.csv")  # 模拟外部系统的衣物护理记录
prompts_dir = str(ROOT_DIR / "prompts")   # 提示词模板目录
log_dir = str(ROOT_DIR / "logs")          # 日志目录（按天落盘）