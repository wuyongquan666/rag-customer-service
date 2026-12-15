"""
Agent 模式智能客服：ReAct 工具调用 + 思考过程可视化 + 个人衣物护理报告
运行：streamlit run app/app_agent.py
"""
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

# 将项目根目录加入模块搜索路径（streamlit 默认只加入脚本所在目录）
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from agent.react_agent import ReactAgent

SESSION_FILE = str(_ROOT / "agent_sessions.json")


def load_session_list():
    if not os.path.exists(SESSION_FILE):
        return []
    with open(SESSION_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_session_list(lst):
    with open(SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump(lst, f, ensure_ascii=False, indent=2)


st.set_page_config(page_title="智能客服 · Agent 模式", layout="wide")

if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()
agent = st.session_state["agent"]

session_list = load_session_list()

if "thread_id" not in st.session_state:
    if session_list:
        st.session_state["thread_id"] = session_list[-1]["tid"]
    else:
        new_tid = str(uuid.uuid4())
        st.session_state["thread_id"] = new_tid
        session_list.append({
            "tid": new_tid,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        save_session_list(session_list)

with st.sidebar:
    st.title("会话管理")
    st.caption("Agent 模式 · ReAct 工具调用")

    if st.button("➕ 新增会话", use_container_width=True):
        new_tid = str(uuid.uuid4())
        session_list.append({
            "tid": new_tid,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        save_session_list(session_list)
        st.session_state["thread_id"] = new_tid
        st.rerun()

    st.divider()
    st.subheader("会话列表")
    for item in reversed(session_list):
        tid_item = item["tid"]
        col1, col2 = st.columns([3, 1])
        with col1:
            active = tid_item == st.session_state["thread_id"]
            if st.button(
                item["create_time"],
                key=f"switch_{tid_item}",
                use_container_width=True,
                type="primary" if active else "secondary",
            ):
                st.session_state["thread_id"] = tid_item
                st.rerun()
        with col2:
            if st.button("🗑", key=f"del_{tid_item}"):
                agent.clear_history(tid_item)
                session_list = [s for s in session_list if s["tid"] != tid_item]
                save_session_list(session_list)
                if st.session_state["thread_id"] == tid_item:
                    if session_list:
                        st.session_state["thread_id"] = session_list[-1]["tid"]
                    else:
                        new_tid = str(uuid.uuid4())
                        session_list.append({
                            "tid": new_tid,
                            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        })
                        save_session_list(session_list)
                        st.session_state["thread_id"] = new_tid
                st.rerun()

    st.divider()
    if st.button("清空当前对话", use_container_width=True):
        agent.clear_history(st.session_state["thread_id"])
        st.session_state["messages"] = []
        st.session_state["loaded_tid"] = None
        st.rerun()

st.title("智能客服 · Agent 模式")
st.caption("自主推理 + 知识库两阶段检索 + 尺码查表 + 个人衣物护理报告")
st.divider()

# 工具函数名 → 用户可读的中文描述
TOOL_LABELS = {
    "rag_summarize": "知识库检索",
    "get_size_recommendation": "尺码查表",
    "get_weather": "天气查询",
    "get_user_location": "位置获取",
    "get_user_id": "用户信息",
    "get_current_month": "当前月份",
    "fetch_external_data": "护理记录查询",
    "fill_context_for_report": "报告准备",
}


def humanize(text: str) -> str:
    for name, label in TOOL_LABELS.items():
        text = text.replace(name, label)
    return text


def render_thinking(items: list) -> None:
    if not items:
        return
    labels = {"thinking": "思考", "tool": "查询结果"}
    with st.expander("🧠 思考过程"):
        for item in items:
            st.markdown(f"**{labels.get(item['type'], item['type'])}：** {humanize(item['content'])}")


def char_generator(text: str):
    for char in text:
        yield char


def is_report(text: str) -> bool:
    """识别报告类回答：Markdown 标题开头且含报告标题（与 report_prompt 的标题约定一致）。"""
    head = text.lstrip()[:60]
    return head.startswith("#") and "个人衣物护理报告" in head


def report_download(text: str, key: str) -> None:
    """报告类回答提供 .md 文件一键下载。"""
    if is_report(text):
        st.download_button(
            "⬇ 下载报告（Markdown）",
            data=text.encode("utf-8"),
            file_name=f"个人衣物护理报告_{datetime.now():%Y%m%d_%H%M%S}.md",
            mime="text/markdown",
            key=key,
        )


tid = st.session_state["thread_id"]
# 切换会话时从持久化历史重建界面缓存
if st.session_state.get("loaded_tid") != tid:
    st.session_state["messages"] = [
        {"role": m["role"], "content": m["content"], "thinking": []}
        for m in agent.get_history(tid)
    ]
    st.session_state["loaded_tid"] = tid

for i, message in enumerate(st.session_state["messages"]):
    with st.chat_message(message["role"]):
        render_thinking(message.get("thinking", []))
        st.markdown(message["content"])
        if message["role"] == "assistant":
            report_download(message["content"], key=f"dl_hist_{i}")

prompt = st.chat_input("试试：毛衣怎么洗？/ 我身高175体重70kg穿什么码？/ 生成我的个人衣物护理报告")
if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt, "thinking": []})

    thinking_items = []
    final_text = ""
    with st.chat_message("assistant"):
        status = st.status("🧠 思考中...", expanded=True)
        with status:
            for item in agent.execute_stream(prompt, tid):
                if item["type"] == "final":
                    final_text = item["content"]
                else:
                    thinking_items.append(item)
                    label = {"thinking": "思考", "tool": "查询结果"}.get(item["type"], item["type"])
                    st.markdown(f"**{label}：** {humanize(item['content'])}")
        status.update(label="🧠 思考完成", state="complete", expanded=False)

        if final_text:
            st.write_stream(char_generator(final_text))
            report_download(final_text, key="dl_live")

    st.session_state["messages"].append({
        "role": "assistant",
        "content": final_text,
        "thinking": thinking_items,
    })
    st.rerun()