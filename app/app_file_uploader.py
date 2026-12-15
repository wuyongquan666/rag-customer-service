"""
基于Streamlit完成WEB网页上传服务

pip install streamlit

Streamlit: 当WEB页面发生变化，则代码重新执行一遍
"""

import sys
from pathlib import Path

# 将项目根目录加入模块搜索路径（streamlit 默认只加入脚本所在目录）
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
from rag.knowledge_base import KnowledgeBaseService

# 添加网页标题
st.title("知识库更新服务")

# session_state是一个字典
if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

# file_uploader 文件上传框（支持 TXT / PDF，多选批量入库）
uploaded_files = st.file_uploader(
    "请上传 TXT / PDF 文件（可多选，批量入库）",
    type=["txt", "pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name
        file_type = uploaded_file.type
        file_size = uploaded_file.size / 1024   # KB

        st.subheader(f"文件名：{file_name}")
        st.write(f"格式：{file_type} | 大小：{file_size:.2f} KB")

        with st.spinner(f"正在处理 {file_name} ..."):
            result = st.session_state["service"].upload_by_bytes(
                uploaded_file.getvalue(), file_name
            )
            st.write(result)

# ---------------- 已入库文档管理 ----------------
st.divider()
st.subheader("已入库文档管理")

if st.session_state.get("delete_result"):
    st.success(st.session_state.pop("delete_result"))

docs = st.session_state["service"].list_documents()
if not docs:
    st.info("知识库为空，请先上传文档。")
else:
    for d in docs:
        col1, col2, col3 = st.columns([4, 3, 1])
        col1.write(d["source"])
        col2.write(f"{d['chunks']} 个文本块 | {d['create_time']}")
        if col3.button("删除", key=f"del_{d['source']}"):
            st.session_state["pending_delete"] = d["source"]
            st.rerun()

# 删除二次确认，防止误删
pending = st.session_state.get("pending_delete")
if pending:
    st.warning(f"确认删除文档「{pending}」？删除后需重新上传才能恢复。")
    c1, c2 = st.columns(2)
    if c1.button("确认删除", type="primary"):
        result = st.session_state["service"].delete_by_source(pending)
        st.session_state.pop("pending_delete", None)
        st.session_state["delete_result"] = result
        st.rerun()
    if c2.button("取消"):
        st.session_state.pop("pending_delete", None)
        st.rerun()