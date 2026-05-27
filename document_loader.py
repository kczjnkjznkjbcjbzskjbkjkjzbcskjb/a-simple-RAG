"""
document_loader.py
====================================================
智能文档加载模块
适用于你的 RAG + LangGraph 项目

功能：
1. 自动加载 PDF / TXT / MD / DOCX
2. PDF 多策略解析
3. OCR 支持（可选）
4. 自动元数据增强
5. 文档质量检查
6. 统一接口供 notebook 调用

作者：你自己的RAG系统
====================================================
"""

import os
import logging

from pathlib import Path
from typing import List

from tqdm import tqdm

# LangChain
from langchain_core.documents import Document

from langchain_community.document_loaders import (
    PyPDFLoader,
    PDFPlumberLoader,
    UnstructuredPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)

# ====================================================
# 日志设置
# ====================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ====================================================
# 智能文档加载器
# ====================================================

class SmartDocumentLoader:
    """
    智能文档加载器
    """

    def __init__(
        self,
        directory_path: str,
        use_ocr: bool = False,
    ):
        """
        Args:
            directory_path:
                文档目录

            use_ocr:
                是否启用OCR
        """

        self.directory_path = Path(directory_path)

        self.use_ocr = use_ocr

        self.supported_formats = {
            ".pdf": self._load_pdf,
            ".txt": self._load_text,
            ".md": self._load_markdown,
            ".docx": self._load_docx,
        }

        # 检查目录
        if not self.directory_path.exists():
            raise FileNotFoundError(
                f"目录不存在: {directory_path}"
            )

    # ====================================================
    # 主入口
    # ====================================================

    def load_all_documents(self) -> List[Document]:
        """
        加载目录下所有支持文档
        """

        all_documents = []

        files = list(
            self.directory_path.glob("**/*")
        )

        # 过滤支持格式
        supported_files = [
            f
            for f in files
            if (
                f.suffix.lower()
                in self.supported_formats
            )
            and f.is_file()
        ]

        if not supported_files:

            logger.warning(
                f"未找到支持文件: {self.directory_path}"
            )

            logger.info(
                f"支持格式: {list(self.supported_formats.keys())}"
            )

            return []

        logger.info(
            f"发现 {len(supported_files)} 个文档"
        )

        # tqdm进度条
        with tqdm(
            total=len(supported_files),
            desc="加载文档"
        ) as pbar:

            for file_path in supported_files:

                try:

                    documents = self._load_single_document(
                        file_path
                    )

                    if documents:

                        all_documents.extend(documents)

                        logger.info(
                            f"✓ {file_path.name} "
                            f"-> {len(documents)} 页/段"
                        )

                    else:

                        logger.warning(
                            f"✗ 空文档: {file_path.name}"
                        )

                except Exception as e:

                    logger.error(
                        f"✗ 加载失败 {file_path.name}: {e}"
                    )

                finally:
                    pbar.update(1)

        logger.info(
            f"总计加载 {len(all_documents)} 个文档片段"
        )

        return all_documents

    # ====================================================
    # 单文档加载
    # ====================================================

    def _load_single_document(
        self,
        file_path: Path,
    ) -> List[Document]:

        ext = file_path.suffix.lower()

        loader_func = self.supported_formats.get(ext)

        if not loader_func:

            logger.warning(
                f"不支持格式: {ext}"
            )

            return []

        return loader_func(str(file_path))

    # ====================================================
    # PDF加载
    # ====================================================

    def _load_pdf(
        self,
        file_path: str,
    ) -> List[Document]:

        documents = []

        # ------------------------------------------------
        # 方案1：Unstructured
        # ------------------------------------------------

        try:

            logger.debug(
                f"Unstructured加载: {file_path}"
            )

            loader = UnstructuredPDFLoader(
                file_path,
                mode="elements",
                strategy="fast",
            )

            documents = loader.load()

            if self._check_document_quality(documents):

                logger.info(
                    f"Unstructured成功: "
                    f"{len(documents)} 个元素"
                )

                return self._enrich_metadata(
                    documents,
                    file_path,
                )

        except Exception as e:

            logger.debug(
                f"Unstructured失败: {e}"
            )

        # ------------------------------------------------
        # 方案2：PDFPlumber
        # ------------------------------------------------

        try:

            logger.debug(
                f"PDFPlumber加载: {file_path}"
            )

            loader = PDFPlumberLoader(
                file_path
            )

            documents = loader.load()

            if (
                documents
                and self._check_document_quality(documents)
            ):

                logger.info(
                    f"PDFPlumber成功: "
                    f"{len(documents)} 页"
                )

                return self._enrich_metadata(
                    documents,
                    file_path,
                )

        except Exception as e:

            logger.debug(
                f"PDFPlumber失败: {e}"
            )

        # ------------------------------------------------
        # 方案3：PyPDF
        # ------------------------------------------------

        try:

            logger.debug(
                f"PyPDF加载: {file_path}"
            )

            loader = PyPDFLoader(
                file_path
            )

            documents = loader.load()

            if documents:

                logger.info(
                    f"PyPDF成功: "
                    f"{len(documents)} 页"
                )

                return self._enrich_metadata(
                    documents,
                    file_path,
                )

        except Exception as e:

            logger.error(
                f"所有PDF方案失败: {e}"
            )

        # ------------------------------------------------
        # OCR
        # ------------------------------------------------

        if self.use_ocr and not documents:

            logger.info(
                f"尝试OCR: {file_path}"
            )

            documents = self._ocr_pdf(file_path)

        return documents

    # ====================================================
    # TXT加载
    # ====================================================

    def _load_text(
        self,
        file_path: str,
    ) -> List[Document]:

        encodings = [
            "utf-8",
            "gbk",
            "gb2312",
            "latin-1",
        ]

        for encoding in encodings:

            try:

                loader = TextLoader(
                    file_path,
                    encoding=encoding,
                    autodetect_encoding=True,
                )

                documents = loader.load()

                if documents:

                    logger.info(
                        f"成功读取TXT "
                        f"(编码: {encoding})"
                    )

                    return self._enrich_metadata(
                        documents,
                        file_path,
                    )

            except UnicodeDecodeError:
                continue

            except Exception as e:

                logger.error(
                    f"TXT加载失败: {e}"
                )

        logger.error(
            f"无法解码文件: {file_path}"
        )

        return []

    # ====================================================
    # Markdown加载
    # ====================================================

    def _load_markdown(
        self,
        file_path: str,
    ) -> List[Document]:

        try:

            loader = UnstructuredMarkdownLoader(
                file_path,
                mode="elements",
            )

            documents = loader.load()

            return self._enrich_metadata(
                documents,
                file_path,
            )

        except Exception as e:

            logger.warning(
                f"Markdown失败，降级TXT: {e}"
            )

            return self._load_text(file_path)

    # ====================================================
    # Word加载
    # ====================================================

    def _load_docx(
        self,
        file_path: str,
    ) -> List[Document]:

        try:

            loader = UnstructuredWordDocumentLoader(
                file_path,
                mode="elements",
            )

            documents = loader.load()

            return self._enrich_metadata(
                documents,
                file_path,
            )

        except Exception as e:

            logger.error(
                f"DOCX加载失败: {e}"
            )

            return []

    # ====================================================
    # OCR
    # ====================================================

    def _ocr_pdf(
        self,
        file_path: str,
    ) -> List[Document]:

        try:

            import pytesseract

            from pdf2image import convert_from_path

            logger.info(
                f"开始OCR: {file_path}"
            )

            images = convert_from_path(
                file_path
            )

            documents = []

            for i, image in enumerate(
                tqdm(images, desc="OCR处理中")
            ):

                text = pytesseract.image_to_string(
                    image,
                    lang="chi_sim+eng",
                )

                if text.strip():

                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": file_path,
                            "page": i + 1,
                            "method": "ocr",
                        }
                    )

                    documents.append(doc)

            logger.info(
                f"OCR完成: {len(documents)} 页"
            )

            return documents

        except Exception as e:

            logger.error(
                f"OCR失败: {e}"
            )

            return []

    # ====================================================
    # 文档质量检查
    # ====================================================

    def _check_document_quality(
        self,
        documents: List[Document],
    ) -> bool:

        if not documents:
            return False

        total_text = "".join([
            doc.page_content
            for doc in documents
        ])

        # 内容太短
        if len(total_text.strip()) < 50:
            return False

        # 可读字符比例
        printable = sum(
            1
            for c in total_text
            if c.isprintable() or c in "\n\r\t"
        )

        ratio = printable / len(total_text)

        return ratio > 0.8

    # ====================================================
    # 元数据增强
    # ====================================================

    def _enrich_metadata(
        self,
        documents: List[Document],
        file_path: str,
    ) -> List[Document]:

        file_obj = Path(file_path)

        for i, doc in enumerate(documents):

            if not doc.metadata:
                doc.metadata = {}

            doc.metadata.update({
                "source": str(file_obj.absolute()),
                "filename": file_obj.name,
                "file_type": file_obj.suffix.lower(),
                "file_size": file_obj.stat().st_size,
                "chunk_index": i,
                "total_chunks": len(documents),
            })

            # PDF页码
            if "page" in doc.metadata:

                doc.metadata["page_number"] = (
                    doc.metadata["page"]
                )

        return documents


# ====================================================
# 对外API
# ====================================================

def load_documents_from_directory(
    directory_path: str = "./docs",
    use_ocr: bool = False,
    verbose: bool = True,
) -> List[Document]:
    """
    对外统一接口

    Example:
        docs = load_documents_from_directory(
            "./books"
        )
    """

    if verbose:
        logger.setLevel(logging.INFO)

    else:
        logger.setLevel(logging.WARNING)

    loader = SmartDocumentLoader(
        directory_path=directory_path,
        use_ocr=use_ocr,
    )

    return loader.load_all_documents()


# ====================================================
# 测试入口
# ====================================================

if __name__ == "__main__":

    print("=" * 60)
    print("document_loader.py 测试")
    print("=" * 60)

    documents = load_documents_from_directory(
        directory_path="./file",
        use_ocr=False,
        verbose=True,
    )

    print(f"\n成功加载 {len(documents)} 个文档")

    if documents:

        print("\n第一个文档示例：")

        print("\nmetadata:")
        print(documents[0].metadata)

        print("\ncontent:")
        print(documents[0].page_content[:500])


