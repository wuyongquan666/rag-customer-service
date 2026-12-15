import sys
from pathlib import Path

# 将项目根目录加入模块搜索路径（streamlit 默认只加入脚本所在目录）
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
from rag.RAG import RagService
import uuid
from datetime import datetime
import json
import os

SESSION_FILE = str(_ROOT / "sessions.json")

def load_session_list():
    if not os.path.exists(SESSION_FILE):
        return []
    with open(SESSION_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_session_list(lst):
    with open(SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump(lst, f, ensure_ascii=False, indent=2)

st.set_page_config(page_title="智能客服", layout="wide")

if "RAG" not in st.session_state:
    st.session_state["RAG"] = RagService()
rag = st.session_state["RAG"]

session_list = load_session_list()

if "thread_id" not in st.session_state:
    if session_list:
        st.session_state["thread_id"] = session_list[-1]["tid"]
    else:
        new_tid = str(uuid.uuid4())
        st.session_state["thread_id"] = new_tid
        session_list.append({
            "tid": new_tid,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        save_session_list(session_list)

with st.sidebar:
    st.title("会话管理")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.info(f"当前时间：{now}")

    if st.button("➕ 新增会话", use_container_width=True):
        new_tid = str(uuid.uuid4())
        session_list.append({
            "tid": new_tid,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        save_session_list(session_list)
        st.session_state["thread_id"] = new_tid
        st.rerun()

    st.divider()
    st.subheader("会话列表")
    for item in reversed(session_list):
        tid = item["tid"]
        create_time = item["create_time"]
        col1, col2 = st.columns([3, 1])
        with col1:
            active = tid == st.session_state["thread_id"]
            if st.button(
                f"{create_time}",
                key=f"switch_{tid}",
                use_container_width=True,
                type="primary" if active else "secondary"
            ):
                st.session_state["thread_id"] = tid
                st.rerun()
        with col2:
            if st.button("🗑", key=f"del_{tid}"):
                session_list = [s for s in session_list if s["tid"] != tid]
                save_session_list(session_list)
                if st.session_state["thread_id"] == tid:
                    if session_list:
                        st.session_state["thread_id"] = session_list[-1]["tid"]
                    else:
                        new_tid = str(uuid.uuid4())
                        session_list.append({
                            "tid": new_tid,
                            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        })
                        save_session_list(session_list)
                        st.session_state["thread_id"] = new_tid
                st.rerun()

st.title("智能客服")
st.divider()

tid = st.session_state["thread_id"]
state = rag.get_state(tid)
history = state.get("messages", [])

for role, content in history:
    st.chat_message(role).write(content)

prompt = st.chat_input()
if prompt:
    st.chat_message("user").write(prompt)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.write("AI 正在思考…")
        full = ""
        for chunk in rag.chat_stream(prompt, tid):
            full += chunk
            placeholder.write(full)
