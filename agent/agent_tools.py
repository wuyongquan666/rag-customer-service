"""
Agent 工具层：服装客服域 8 个工具
- rag_summarize            知识库两阶段检索（向量召回+重排序）+ 历史增强总结
- get_size_recommendation  确定性尺码表查表
- get_weather / get_user_location  模拟天气/定位（穿搭与晾晒建议用）
- get_user_id / get_current_month / fetch_external_data / fill_context_for_report  报告工具链
"""
import csv
import json
import random
from datetime import datetime
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langgraph.prebuilt import ToolRuntime

import config_data as config
from utils.logger_handler import logger
from utils.prompt_loader import load_rag_prompt
from rag.vector_stores import VectorStoreService


# ---------------- RAG 总结服务（复用项目两阶段检索） ----------------
class RagSummarizeService:
    def __init__(self):
        embedding = OpenAIEmbeddings(
            model=config.embedding_model_name,
            base_url=config.embedding_base_url,
            api_key=config.embedding_api_key,
        )
        self.retriever = VectorStoreService(embedding=embedding).get_retriever()
        self.model = init_chat_model(
            model=config.chat_model_name,
            model_provider="openai",
            api_key=config.chat_api_key,
            base_url=config.chat_base_url,
            max_retries=5,          # 429/瞬时错误自动指数退避重试
        )
        self.chain = (
            PromptTemplate.from_template(load_rag_prompt())
            | self.model
            | StrOutputParser()
        )

    def summarize(self, query: str, history_text: str) -> str:
        docs = self.retriever.invoke(query)
        context = "\n".join(
            f"【参考资料{i}】{d.page_content}（来源：{d.metadata.get('source', '未知')}）"
            for i, d in enumerate(docs, 1)
        ) or "未检索到相关资料"
        return self.chain.invoke(
            {"input": query, "context": context, "history": history_text}
        )


_rag = RagSummarizeService()


def _history_from_state(state, query: str) -> str:
    """从 Agent 图状态提取最近窗口的历史（仅用户提问+最终回答），供 RAG 理解指代。"""
    pairs = []
    for m in (state or {}).get("messages", []):
        if isinstance(m, HumanMessage):
            pairs.append(("用户", m.content))
        elif isinstance(m, AIMessage) and not m.tool_calls and m.content:
            content = m.content if isinstance(m.content, str) else str(m.content)
            pairs.append(("助手", content))
    # 当前提问已单独作为 query 传入，从历史中剔除避免重复
    if pairs and pairs[-1][0] == "用户" and pairs[-1][1] == query:
        pairs.pop()
    pairs = pairs[-config.rag_history_window:]
    return "\n".join(f"{role}：{content}" for role, content in pairs) or "无"


@tool(description="从服装知识库检索并总结参考资料（尺码推荐/洗涤养护/颜色穿搭）。query 必须是脱离上下文也能独立检索的完整检索词")
def rag_summarize(query: str, runtime: ToolRuntime) -> str:
    history_text = _history_from_state(runtime.state, query)
    logger.debug(f"[rag_summarize] query={query!r}，历史窗口={len(history_text)}字符")
    return _rag.summarize(query, history_text)


# ---------------- 尺码查表（与 data/尺码推荐.txt 口径一致） ----------------
_SIZE_CHART = [
    ("S", 160, 165, 45, 55),
    ("M", 165, 170, 55, 62),
    ("L", 170, 175, 62, 70),
    ("XL", 175, 180, 70, 78),
    ("XXL", 180, 185, 78, 85),
]


@tool(description="根据身高(cm)和体重(kg)按标准尺码表精确推荐服装尺码。用户给出具体身高体重询问尺码时优先使用本工具")
def get_size_recommendation(height_cm: float, weight_kg: float) -> str:
    both = [r for r in _SIZE_CHART if r[1] <= height_cm <= r[2] and r[3] <= weight_kg <= r[4]]
    if both:
        s, h1, h2, w1, w2 = both[0]
        return (f"推荐 {s} 码。您的身高 {height_cm:g}cm、体重 {weight_kg:g}kg 均在 {s} 码区间内"
                f"（身高 {h1}-{h2}cm，体重 {w1}-{w2}kg）。")
    by_weight = [r for r in _SIZE_CHART if r[3] <= weight_kg <= r[4]]
    if by_weight:
        s, h1, h2, w1, w2 = by_weight[0]
        return (f"按体重 {weight_kg:g}kg 推荐 {s} 码（体重 {w1}-{w2}kg），但身高 {height_cm:g}cm 不在该码"
                f"身高区间（{h1}-{h2}cm）内，建议结合版型试穿确认，或咨询人工客服。")
    by_height = [r for r in _SIZE_CHART if r[1] <= height_cm <= r[2]]
    if by_height:
        s, h1, h2, w1, w2 = by_height[0]
        return (f"按身高 {height_cm:g}cm 对应 {s} 码（身高 {h1}-{h2}cm），但体重 {weight_kg:g}kg 不在该码"
                f"体重区间（{w1}-{w2}kg）内，建议咨询人工客服确认版型。")
    return ("身高或体重超出标准尺码表范围（S-XXL 覆盖身高 160-185cm、体重 45-85kg），"
            "建议联系人工客服获取定制尺码建议。")


# ---------------- 模拟环境工具（演示用，非真实接口） ----------------
@tool(description="获取指定城市的天气（模拟数据），用于穿搭与洗涤晾晒建议")
def get_weather(city: str) -> str:
    return f"{city}今日天气：晴，气温18-26摄氏度，空气湿度55%，微风，紫外线中等，适宜户外晾晒"


@tool(description="获取用户所在城市的名称（模拟数据），常与 get_weather 配套使用")
def get_user_location() -> str:
    return random.choice(["杭州", "深圳", "合肥", "成都"])


# ---------------- 报告工具链 ----------------
_USER_IDS = [str(i) for i in range(1001, 1011)]
_external_data: dict = {}


def _load_external_data():
    if _external_data:
        return
    path = Path(config.external_data_path)
    if not path.exists():
        raise FileNotFoundError(f"外部数据文件 {path} 不存在")
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid, month = row["user_id"], row["month"]
            record = {k: v for k, v in row.items() if k not in ("user_id", "month")}
            _external_data.setdefault(uid, {})[month] = record


@tool(description="获取用户的ID（数字字符串，如1001），生成个人护理报告前用于确认用户身份")
def get_user_id() -> str:
    return random.choice(_USER_IDS)


@tool(description="获取当前月份，格式严格为YYYY-MM，用户未指定报告月份时使用")
def get_current_month() -> str:
    return datetime.now().strftime("%Y-%m")


@tool(description="从外部系统获取指定用户在指定月份的衣物购买与护理记录，返回JSON字符串；未检索到返回空字符串")
def fetch_external_data(user_id: str, month: str) -> str:
    _load_external_data()
    record = _external_data.get(user_id, {}).get(month)
    if record is None:
        logger.warning(f"[fetch_external_data] 未检索到用户{user_id}在{month}的护理记录")
        return ""
    return json.dumps(record, ensure_ascii=False)


@tool(description="无入参。调用后触发中间件为报告生成场景动态切换提示词；仅识别到生成/查询个人衣物护理报告意图时调用，非报告场景严禁调用")
def fill_context_for_report() -> str:
    return "报告上下文注入完成，系统已切换为报告生成模式"


if __name__ == "__main__":
    print(get_size_recommendation.invoke({"height_cm": 176, "weight_kg": 72}))
    print(get_weather.invoke({"city": "杭州"}))
    print(get_current_month.invoke({}))
    print(fetch_external_data.invoke({"user_id": "1001", "month": get_current_month.invoke({})}))