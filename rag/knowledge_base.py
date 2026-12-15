import os
import sys

# 支持直接以脚本路径运行（python -m 方式不受影响）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config_data as config
import hashlib
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime
from langchain_openai import OpenAIEmbeddings


def check_md5(md5_str: str):
    if not os.path.exists(config.md5_path):
        open(config.md5_path, "w", encoding="utf-8").close()
        return False
    else:
        for line in open(config.md5_path, "r", encoding="utf-8").readlines():
            line = line.strip()
            if line == md5_str:
                return True
        return False


def save_md5(md5_str: str):
    with open(config.md5_path, "a", encoding="utf-8") as f:
        f.write(md5_str + '\n')


def get_string_md5(input_str: str, encoding='utf-8'):
    str_bytes = input_str.encode(encoding=encoding)
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    return md5_obj.hexdigest()


def extract_pdf_text(data: bytes) -> str:
    """从 PDF 字节流提取文本，扫描件等无文本层时返回空字符串。"""
    import io
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config.persist_directory, exist_ok=True)

        self.embedding = OpenAIEmbeddings(
            model=config.embedding_model_name,
            base_url=config.embedding_base_url,
            api_key=config.embedding_api_key,
        )

        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )

        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len
        )

    def upload_by_str(self, data: str, filename):
        md5_hex = get_string_md5(data)

        if check_md5(md5_hex):
            return "[跳过]内容已经存在在知识库中"

        if len(data) > config.max_spliter_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "吴",
            "md5": md5_hex,
        }

        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks]
        )

        save_md5(md5_hex)
        return "[成功]内容已上传至知识库"

    def upload_by_bytes(self, data: bytes, filename: str):
        """按扩展名分发入库：pdf 提取文本，txt 按 UTF-8 解码。"""
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            text = extract_pdf_text(data)
            if not text:
                return "[失败]PDF无可提取文本（可能为扫描件），请先转换为文字版"
        elif ext == ".txt":
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                return "[失败]TXT非UTF-8编码，请转换编码后重新上传"
        else:
            return f"[失败]不支持的文件类型：{ext}（仅支持 txt / pdf）"
        return self.upload_by_str(text, filename)

    def list_documents(self):
        result = self.chroma.get(include=["metadatas"])
        docs = {}
        for meta in result.get("metadatas", []):
            source = meta.get("source", "未知来源")
            if source not in docs:
                docs[source] = {
                    "source": source,
                    "chunks": 0,
                    "create_time": meta.get("create_time", ""),
                }
            docs[source]["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["create_time"])

    def delete_by_source(self, filename):
        """按来源文件名删除全部文本块，并同步清理 MD5 去重记录。"""
        result = self.chroma.get(where={"source": filename}, include=["metadatas"])
        ids = result.get("ids", [])
        if not ids:
            return "[跳过]知识库中没有该文档"

        md5s = {m.get("md5") for m in result.get("metadatas", []) if m.get("md5")}
        self.chroma.delete(ids=ids)
        for md5_hex in md5s:
            remove_md5(md5_hex)

        if len(md5s) < len(ids) and not md5s:
            return (f"[成功]已删除 {filename}（{len(ids)} 个文本块）。"
                    "注意：该文档为旧版入库，无 MD5 映射，如需重新上传请手动清理 md5.text 对应记录")
        return f"[成功]已删除 {filename}（{len(ids)} 个文本块），可重新上传"


def remove_md5(md5_str: str):
    if not os.path.exists(config.md5_path):
        return
    with open(config.md5_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()]
    lines = [line for line in lines if line and line != md5_str]
    with open(config.md5_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))