
"""
全局配置

API Key 通过环境变量注入，切勿将真实密钥硬编码在代码中并提交到仓库：
    DASHSCOPE_API_KEY    阿里云百炼（通义千问）API Key
    SILICONFLOW_API_KEY  硅基流动（嵌入模型）API Key
"""
import os

md5_path = "md5.text"

# Chroma
collection_name = "rag"
persist_directory = "./chroma_db"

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