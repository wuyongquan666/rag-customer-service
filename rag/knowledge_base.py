"""
知识库
"""
import os
import config_data as config
import hashlib
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime
from langchain_openai import OpenAIEmbeddings


def check_md5(md5_str: str):
    """检查传入的md5字符串是否已经被处理过
        return False(md5未处理过) True（已经处理过，已有记录）
    """
    if not os.path.exists(config.md5_path):
        # if进入表示文件不存在，md5未处理
        open(config.md5_path, "w", encoding="utf-8").close()
        return False
    else:
        for line in open(config.md5_path, "r", encoding="utf-8").readlines():
            line = line.strip()  # 处理字符串前后的空格和回车
            if line == md5_str:
                return True  # 已处理过
        return False


def save_md5(md5_str: str):
    """将传入的md5字符串，记录到文件内保存"""
    with open(config.md5_path, "a", encoding="utf-8") as f:
        f.write(md5_str + '\n')


def get_string_md5(input_str: str, encoding='utf-8'):
    """将传入的字符串转换为md5字符串"""

    # 将字符串转换为bytes字节数组
    str_bytes = input_str.encode(encoding=encoding)

    # 创建md5对象
    md5_obj = hashlib.md5()  # 得到md5对象
    md5_obj.update(str_bytes)  # 更新内容（传入即将要转换的字节数组）
    md5_hex = md5_obj.hexdigest()  # 得到md5的十六进制字符串

    return md5_hex


def extract_pdf_text(data: bytes) -> str:
    """从 PDF 字节流提取文本（pypdf）。扫描件等无文本层的 PDF 返回空字符串。"""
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
        """将传入的字符串，进行向量化，存入向量数据库中"""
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
        """按扩展名分发入库：.pdf 提取文本，.txt 按 UTF-8 解码，复用 upload_by_str 的去重与分割。"""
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
        """列出已入库文档：按来源文件名聚合块数与入库时间。"""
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
        """按来源文件名删除文档的全部文本块，并同步清理 MD5 去重记录。"""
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
    """从 MD5 记录文件中移除指定记录（删除文档时调用）。"""
    if not os.path.exists(config.md5_path):
        return
    with open(config.md5_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()]
    lines = [line for line in lines if line and line != md5_str]
    with open(config.md5_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


if __name__ == "__main__":
    service = KnowledgeBaseService()
    r = service.upload_by_str("吴某", "testfile")
    print(r)
