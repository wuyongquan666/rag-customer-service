import os
import sys

# 支持直接以脚本路径运行（python -m 方式不受影响）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import json
import time
import urllib.error
import urllib.request
from typing import Any, List

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings

import config_data as config


def siliconflow_rerank(api_key: str, model: str, query: str,
                       documents: List[str], top_n: int,
                       max_retries: int = 3) -> List[int]:
    """调用 SiliconFlow 重排序接口，返回按相关度降序的原文档下标。"""
    url = config.rerank_base_url.rstrip("/") + "/rerank"
    payload = json.dumps({
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": top_n,
    }).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            ordered = sorted(
                result["results"],
                key=lambda r: r["relevance_score"],
                reverse=True,
            )
            return [r["index"] for r in ordered]
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
        except urllib.error.URLError:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    return list(range(min(top_n, len(documents))))


class RerankRetriever(BaseRetriever):
    """两阶段检索：向量召回 -> 重排序 -> Top-k；重排序异常时回退向量检索。"""

    vector_store: Any
    api_key: str
    model: str
    candidates: int
    top_k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        docs = self.vector_store.similarity_search(query, k=self.candidates)
        if not docs:
            return []
        try:
            order = siliconflow_rerank(
                self.api_key, self.model, query,
                [d.page_content for d in docs], self.top_k,
            )
            return [docs[i] for i in order[: self.top_k]]
        except Exception:
            # 回退：重排序不可用时退化为纯向量检索
            return docs[: self.top_k]


class VectorStoreService(object):
    def __init__(self, embedding):
        self.embedding = embedding

        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory
        )

    def get_retriever(self):
        """返回检索器：默认两阶段（向量召回 + 重排序），可由 use_rerank 关闭。"""
        if config.use_rerank:
            return RerankRetriever(
                vector_store=self.vector_store,
                api_key=config.embedding_api_key,
                model=config.rerank_model_name,
                candidates=config.rerank_candidates,
                top_k=config.top_k,
            )
        return self.vector_store.as_retriever(search_kwargs={
            "k": config.top_k,
        })


if __name__ == '__main__':
    embedding = OpenAIEmbeddings(
        model=config.embedding_model_name,
        base_url=config.embedding_base_url,
        api_key=config.embedding_api_key
    )
    retriever = VectorStoreService(embedding).get_retriever()

    res = retriever.invoke("我的体重是62kg，身高173cm，尺码推荐")
    print(res)