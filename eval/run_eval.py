"""
RAG 检索质量消融评测

评测对象：项目实际使用的检索栈（SiliconFlow bge-m3 嵌入 + Chroma 向量检索），
可选叠加 SiliconFlow bge-reranker-v2-m3 重排序。

指标（对每条问题）：
  Hit@k        前 k 个召回块中是否包含标准答案所在文档（文档级命中）
  Answerable@k 前 k 个召回块的文本是否覆盖全部答案要点组（可回答率）
  Coverage@k   答案要点组被覆盖的比例（上下文召回率代理）
  MRR@5        首个正确来源文档的倒数排名（截断到 5）

消融维度：chunk_size(200/500/1000) × top_k(1/2/3/5) × rerank(开/关)

用法：
  python eval/run_eval.py                 # 完整消融（需 SILICONFLOW_API_KEY）
  python eval/run_eval.py --no-rerank     # 只测向量检索，不调用重排序
  python eval/run_eval.py --limit 3       # 冒烟测试：每个配置只跑前 3 题

输出：eval/results/{summary.csv, details.json, report.md}
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
import urllib.error

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import config_data as config  # noqa: E402
from langchain_chroma import Chroma  # noqa: E402
from langchain_openai import OpenAIEmbeddings  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

RERANK_URL = "https://api.siliconflow.cn/v1/rerank"


def load_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["cases"]


def load_documents():
    docs = []
    data_dir = os.path.join(PROJECT_ROOT, "data")
    for name in sorted(os.listdir(data_dir)):
        if name.endswith(".txt"):
            with open(os.path.join(data_dir, name), "r", encoding="utf-8") as f:
                docs.append((name, f.read()))
    return docs


def build_store(embedding, docs, chunk_size, cache_dir):
    """按 chunk_size 构建（或复用缓存的）向量库，返回 Chroma 实例。"""
    overlap = chunk_size // 10
    store_dir = os.path.join(cache_dir, f"chroma_cs{chunk_size}")
    marker_path = os.path.join(store_dir, "build_marker.json")
    content_md5 = hashlib.md5(
        "".join(text for _, text in docs).encode("utf-8")
    ).hexdigest()
    marker = {
        "content_md5": content_md5,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "embedding_model": config.embedding_model_name,
    }

    if os.path.exists(marker_path):
        with open(marker_path, "r", encoding="utf-8") as f:
            if json.load(f) == marker:
                print(f"  [缓存] 复用向量库 {store_dir}")
                return Chroma(
                    collection_name="eval",
                    embedding_function=embedding,
                    persist_directory=store_dir,
                )
        shutil.rmtree(store_dir, ignore_errors=True)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=config.separators,
        length_function=len,
    )
    chunks, metadatas = [], []
    for name, text in docs:
        pieces = splitter.split_text(text) if len(text) > chunk_size else [text]
        chunks.extend(pieces)
        metadatas.extend({"source": name} for _ in pieces)

    os.makedirs(store_dir, exist_ok=True)
    store = Chroma(
        collection_name="eval",
        embedding_function=embedding,
        persist_directory=store_dir,
    )
    store.add_texts(chunks, metadatas=metadatas)
    with open(marker_path, "w", encoding="utf-8") as f:
        json.dump(marker, f, ensure_ascii=False)
    print(f"  [构建] chunk_size={chunk_size} overlap={overlap} 共 {len(chunks)} 块")
    return store


def rerank(api_key, model, query, documents, top_n, max_retries=4):
    """调用 SiliconFlow 重排序接口，返回按相关度降序的原文档下标列表。"""
    payload = json.dumps({
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": top_n,
    }).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            RERANK_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            ordered = sorted(result["results"], key=lambda r: r["relevance_score"], reverse=True)
            return [r["index"] for r in ordered]
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"重排序接口失败 HTTP {e.code}: {e.read().decode('utf-8', 'ignore')}")
        except urllib.error.URLError:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise


def metrics_for_ranking(ranked_docs, case, ks):
    """ranked_docs: 按相关度排序的 (source, text) 列表。"""
    out = {}
    max_k = max(ks)
    rr = 0.0
    for rank, (source, _) in enumerate(ranked_docs[:max_k], start=1):
        if source == case["source"]:
            rr = 1.0 / rank
            break
    groups = case["keywords"]
    for k in ks:
        topk = ranked_docs[:k]
        hit = any(s == case["source"] for s, _ in topk)
        joined = "\n".join(t for _, t in topk)
        covered = sum(any(alias in joined for alias in group) for group in groups)
        out[k] = {
            "hit": float(hit),
            "coverage": covered / len(groups),
            "answerable": float(covered == len(groups)),
        }
    out["mrr"] = rr
    return out


def evaluate(args):
    api_key = config.embedding_api_key
    if not api_key:
        sys.exit("错误：未设置 SILICONFLOW_API_KEY 环境变量（嵌入与重排序均依赖它）")

    cases = load_dataset(args.dataset)
    if args.limit:
        cases = cases[: args.limit]
    docs = load_documents()
    ks = sorted(args.ks)
    max_k = max(ks)
    pool_size = max(max_k, args.rerank_candidates) if args.rerank else max_k

    embedding = OpenAIEmbeddings(
        model=config.embedding_model_name,
        base_url=config.embedding_base_url,
        api_key=api_key,
    )

    os.makedirs(args.out, exist_ok=True)
    rows, details = [], []

    for chunk_size in args.chunk_sizes:
        print(f"\n=== chunk_size={chunk_size} ===")
        store = build_store(embedding, docs, chunk_size, args.cache_dir)
        modes = [False, True] if args.rerank else [False]
        for use_rerank in modes:
            mode_name = "vector+rerank" if use_rerank else "vector"
            agg = {k: {"hit": 0.0, "coverage": 0.0, "answerable": 0.0} for k in ks}
            mrr_sum = 0.0
            for i, case in enumerate(cases, 1):
                candidates = store.similarity_search(case["question"], k=pool_size)
                ranked = [(d.metadata["source"], d.page_content) for d in candidates]
                if use_rerank:
                    order = rerank(
                        api_key, args.rerank_model, case["question"],
                        [t for _, t in ranked], max_k,
                    )
                    ranked = [ranked[j] for j in order]
                    time.sleep(args.sleep)
                m = metrics_for_ranking(ranked, case, ks)
                mrr_sum += m["mrr"]
                for k in ks:
                    for key in agg[k]:
                        agg[k][key] += m[k][key]
                details.append({
                    "chunk_size": chunk_size, "mode": mode_name, "id": case["id"],
                    "question": case["question"], "expected_source": case["source"],
                    "retrieved_sources": [s for s, _ in ranked[:max_k]],
                    "metrics": {str(k): m[k] for k in ks} | {"mrr": m["mrr"]},
                })
                time.sleep(args.sleep)
                print(f"  [{mode_name}] {i}/{len(cases)} {case['id']}", flush=True)
            n = len(cases)
            for k in ks:
                rows.append({
                    "chunk_size": chunk_size, "overlap": chunk_size // 10,
                    "mode": mode_name, "k": k,
                    "hit_rate": round(agg[k]["hit"] / n, 4),
                    "answerable_rate": round(agg[k]["answerable"] / n, 4),
                    "coverage": round(agg[k]["coverage"] / n, 4),
                    "mrr_at_5": round(mrr_sum / n, 4),
                })

    write_outputs(rows, details, cases, ks, args)
    print(f"\n完成：结果已写入 {args.out}")


def write_outputs(rows, details, cases, ks, args):
    csv_path = os.path.join(args.out, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.out, "details.json"), "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)

    def get(cs, mode, k, field):
        for r in rows:
            if r["chunk_size"] == cs and r["mode"] == mode and r["k"] == k:
                return r[field]
        return None

    modes = sorted({r["mode"] for r in rows})
    lines = [
        "# RAG 检索质量消融评测报告", "",
        f"- 测试集：{len(cases)} 题（`eval/qa_dataset.json`，覆盖 data/ 三份文档）",
        f"- 嵌入模型：`{config.embedding_model_name}`（SiliconFlow）",
        f"- 重排序模型：`{args.rerank_model}`（候选 {args.rerank_candidates} 条）" if args.rerank else "- 重排序：未启用",
        "- 指标：Hit@k = 召回中包含正确来源文档；Ans@k = 召回文本覆盖全部答案要点；MRR@5 = 正确来源倒数排名", "",
    ]
    for field, title in [("hit_rate", "Hit@k（文档级命中率）"), ("answerable_rate", "Answerable@k（可回答率）")]:
        lines += [f"## {title}", "",
                  "| chunk_size | 检索方式 | " + " | ".join(f"k={k}" for k in ks) + " | MRR@5 |",
                  "|---|---|" + "---|" * (len(ks) + 1)]
        for cs in args.chunk_sizes:
            for mode in modes:
                cells = [f"{get(cs, mode, k, field):.2%}" for k in ks]
                mrr = get(cs, mode, ks[0], "mrr_at_5")
                lines.append(f"| {cs} | {mode} | " + " | ".join(cells) + f" | {mrr:.4f} |")
        lines.append("")
    lines += ["## 项目默认配置（chunk_size=1000, top_k=2, 无重排序）失败样例", ""]
    fails = [d for d in details
             if d["chunk_size"] == 1000 and d["mode"] == "vector"
             and d["metrics"].get("2", {}).get("answerable", 1.0) < 1.0]
    if fails:
        for d in fails:
            lines.append(f"- **{d['id']}** {d['question']}（期望来源 {d['expected_source']}，实际召回 {d['retrieved_sources']}）")
    else:
        lines.append("无（默认配置下全部问题可回答）")
    lines.append("")
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="RAG 检索消融评测")
    parser.add_argument("--dataset", default=os.path.join(os.path.dirname(__file__), "qa_dataset.json"))
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[200, 500, 1000])
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5])
    parser.add_argument("--rerank", dest="rerank", action="store_true", default=True)
    parser.add_argument("--no-rerank", dest="rerank", action="store_false")
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--rerank-candidates", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="冒烟测试：只跑前 N 题")
    parser.add_argument("--sleep", type=float, default=0.15, help="API 调用间隔秒数")
    parser.add_argument("--cache-dir", default=os.path.join(os.path.dirname(__file__), ".cache"))
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()