import os
import sys

# 支持直接以脚本路径运行（python -m 方式不受影响）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import sqlite3
from langchain_core.output_parsers import StrOutputParser
from rag.vector_stores import VectorStoreService
import config_data as config
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from typing import List, Annotated
from typing_extensions import TypedDict
import operator


class State(TypedDict):
    messages: Annotated[List, operator.add]
    context: str


class RagService:
    def __init__(self):
        embedding = OpenAIEmbeddings(
            model=config.embedding_model_name,
            base_url=config.embedding_base_url,
            api_key=config.embedding_api_key,
        )
        self.vector_service = VectorStoreService(embedding=embedding)

        self.model = init_chat_model(
            model=config.chat_model_name,
            model_provider="openai",
            api_key=config.chat_api_key,
            base_url=config.chat_base_url,
            streaming=True,
        )

        self.conn_str = config.checkpoint_path
        self.conn = sqlite3.connect(self.conn_str, check_same_thread=False)
        self.saver = SqliteSaver(self.conn)
        self.saver.setup()

        self.graph = self._build_graph()

    def retrieve_node(self, state: State):
        last_user_msg = state["messages"][-1][1]
        retriever = self.vector_service.get_retriever()
        docs = retriever.invoke(last_user_msg)
        context_text = "\n\n".join(d.page_content for d in docs)
        return {"context": context_text}

    def _build_graph(self):
        builder = StateGraph(State)
        builder.add_node("retrieve", self.retrieve_node)
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", END)
        return builder.compile(checkpointer=self.saver)

    def chat_stream(self, user_query: str, thread_id: str):
        thread_config = {"configurable": {"thread_id": thread_id}}

        snapshot = self.graph.invoke(
            {"messages": [("user", user_query)]},
            config=thread_config
        )
        context = snapshot["context"]
        messages = snapshot["messages"]

        prompt_template = ChatPromptTemplate.from_messages([
            ("system",
             "你是知识库问答助手，优先使用下面的上下文回答用户问题。\n"
             "【上下文】：{context}"),
            ("placeholder", "{messages}")
        ])
        chain = prompt_template | self.model | StrOutputParser()

        full_ans = ""
        for chunk in chain.stream({"context": context, "messages": messages}):
            full_ans += chunk
            yield chunk

        self.graph.invoke(
            {"messages": [("assistant", full_ans)]},
            config=thread_config
        )

    def get_state(self, thread_id: str):
        cfg = {"configurable": {"thread_id": thread_id}}
        try:
            snap = self.graph.get_state(cfg)
            return snap.values
        except Exception:
            return {"messages": []}


if __name__ == "__main__":
    rag = RagService()
    for c in rag.chat_stream("我身高170体重60kg穿什么码？", "user_01"):
        print(c, end="")
