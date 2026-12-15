"""ReAct Agent：create_agent + 中间件 + SQLite 会话记忆"""
import os
import sys

# 支持直接以脚本路径运行（python -m 方式不受影响）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import sqlite3
import warnings

# LangGraph 序列化运行时 context 时的已知无害告警（不影响功能），过滤以保持控制台整洁
warnings.filterwarnings("ignore", message=r"Pydantic serializer warnings.*")

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from typing_extensions import TypedDict

import config_data as config
from agent.agent_middleware import log_before_model, monitor_tool, report_prompt_switch
from agent.agent_tools import (
    fetch_external_data,
    fill_context_for_report,
    get_current_month,
    get_size_recommendation,
    get_user_id,
    get_user_location,
    get_weather,
    rag_summarize,
)
from utils.prompt_loader import load_system_prompt


class AgentContext(TypedDict):
    """运行时上下文结构：报告提示词切换标记（由 monitor_tool 中间件写入）。"""
    report_prompt_switch: bool


class ReactAgent:
    def __init__(self):
        self.model = init_chat_model(
            model=config.chat_model_name,
            model_provider="openai",
            api_key=config.chat_api_key,
            base_url=config.chat_base_url,
            streaming=True,
            max_retries=5,          # 429/瞬时错误自动指数退避重试
        )
        self.conn = sqlite3.connect(config.agent_checkpoint_path, check_same_thread=False)
        self.saver = SqliteSaver(self.conn)
        self.saver.setup()

        self.agent = create_agent(
            model=self.model,
            tools=[
                rag_summarize, get_size_recommendation, get_weather, get_user_location,
                get_user_id, get_current_month, fetch_external_data, fill_context_for_report,
            ],
            system_prompt=load_system_prompt(),
            middleware=[log_before_model, monitor_tool, report_prompt_switch],
            checkpointer=self.saver,
            context_schema=AgentContext,
        )

    def execute_stream(self, query: str, session_id: str = "default"):
        """流式执行一轮对话，产出 {"type": thinking|tool|final, "content": str} 事件。"""
        run_config = {
            "configurable": {"thread_id": session_id},
            "recursion_limit": config.agent_recursion_limit,
        }
        for chunk in self.agent.stream(
            {"messages": [{"role": "user", "content": query}]},
            config=run_config,
            context={"report_prompt_switch": False},
            stream_mode="values",
        ):
            latest = chunk["messages"][-1]
            if isinstance(latest, AIMessage):
                content = latest.content.strip() if isinstance(latest.content, str) else str(latest.content)
                # 空 content 通常是纯工具调用轮，无可展示文本，跳过
                if not content:
                    continue
                if latest.tool_calls:
                    yield {"type": "thinking", "content": content}
                else:
                    yield {"type": "final", "content": content}
            elif isinstance(latest, ToolMessage):
                content = latest.content if isinstance(latest.content, str) else str(latest.content)
                yield {"type": "tool", "content": content}

    def get_history(self, session_id: str):
        """读取持久化的用户提问与最终回答（过滤工具过渡消息），供前端切换会话时渲染。"""
        try:
            snap = self.agent.get_state({"configurable": {"thread_id": session_id}})
            messages = snap.values.get("messages", [])
        except Exception:
            return []
        out = []
        for m in messages:
            if isinstance(m, HumanMessage):
                out.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage) and not m.tool_calls and m.content:
                content = m.content if isinstance(m.content, str) else str(m.content)
                out.append({"role": "assistant", "content": content})
        return out

    def clear_history(self, session_id: str):
        self.saver.delete_thread(session_id)


if __name__ == "__main__":
    agent = ReactAgent()
    for q in ["毛衣怎么洗不容易变形", "那它能用漂白剂吗"]:
        print(f"\n===== 用户：{q} =====")
        for item in agent.execute_stream(q, "session_test"):
            print(f"[{item['type']}] {item['content']}", flush=True)