"""
基于Streamlit完成WEB网页上传服务

pip install streamlit

Streamlit: 当WEB页面发生变化，则代码重新执行一遍
"""

import streamlit as st
from knowledge_base import KnowledgeBaseService
import time

# 添加网页标题
st.title("知识库更新服务")

# session_state是一个字典
if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

# file_uploader 文件上传框
uploaded_file = st.file_uploader(
    "请上传TXT文件",
    type=["txt"],
    accept_multiple_files=False,        # False表示仅接受一个文件的上传
)

if uploaded_file is not None:
    # 提取文件的名称、类型和大小
    file_name = uploaded_file.name
    file_type = uploaded_file.type
    file_size = uploaded_file.size / 1024   # 文件大小单位为KB

    st.subheader(f"文件名：{file_name}")      # 子标题
    st.write(f"格式：{file_type} | 大小：{file_size:.2f} KB")     # 正常大小文本

    # get_value -> bytes -> decode('utf-8')
    text = uploaded_file.getvalue().decode('utf-8')

    with st.spinner("正在处理文件..."):       # 在sping内的代码执行过程中，会有一个转圈动画
        time.sleep(1)
        result = st.session_state["service"].upload_by_str(text, file_name)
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