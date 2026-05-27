"""
splitter.py
====================================================
文档分割模块（模块化版本）
适用于你的 RAG + LangGraph 项目

功能：
1. 智能文档分割
2. 学术文档优化
3. Token / Recursive 双模式
4. 自动清洗文本
5. 分割质量分析
6. 提供简单API供 notebook 调用

作者：你自己的RAG系统
====================================================
"""

import logging
import re
from typing import List, Dict
from collections import Counter

from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

# ====================================================
# 日志设置
# ====================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ====================================================
# 智能文档分割器
# ====================================================

class SmartDocumentSplitter:
    """
    智能文档分割器
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: List[str] = None,
    ):
        """
        Args:
            chunk_size:
                每个chunk大小

            chunk_overlap:
                chunk重叠大小

            separators:
                自定义分隔符
        """

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # 默认中英文分隔符
        self.separators = separators or [
            "\n\n\n",
            "\n\n",
            "\n",

            # 中文
            "。",
            "！",
            "？",
            "；",
            "，",

            # 英文
            ". ",
            "! ",
            "? ",
            "; ",
            ", ",

            # 最后fallback
            " ",
            "",
        ]

        # 学术文档分隔符
        self.academic_separators = [
            "\n\n\n",
            "\n\n",

            # 学术结构
            "Chapter",
            "CHAPTER",
            "Section",
            "Theorem",
            "Lemma",
            "Proof",

            # Markdown
            "# ",
            "## ",
            "### ",

            "\n",
            "。",
            ". ",
            "；",
            "; ",
            " ",
            "",
        ]

    # ====================================================
    # 主入口
    # ====================================================

    def split_documents(
        self,
        documents: List[Document],
        use_token_splitter: bool = False,
        is_academic: bool = False,
    ) -> List[Document]:
        """
        主分割函数
        """

        if not documents:
            logger.warning("没有文档需要分割")
            return []

        logger.info(f"开始分割 {len(documents)} 个文档")

        # 文档分析
        stats = self._analyze_documents(documents)

        logger.info(
            f"平均长度: {stats['avg_length']:.0f} 字符"
        )

        # 选择splitter
        if use_token_splitter:
            splitter = self._create_token_splitter()

        elif is_academic:
            splitter = self._create_academic_splitter()

        else:
            splitter = self._create_default_splitter()

        # 执行分割
        splits = splitter.split_documents(documents)

        # 后处理
        splits = self._post_process_splits(splits)

        # 质量分析
        report = self._check_split_quality(splits)

        logger.info(f"分割完成：{len(splits)} 个chunk")
        logger.info(f"质量报告：{report}")

        return splits

    # ====================================================
    # 创建不同Splitter
    # ====================================================

    def _create_default_splitter(self):

        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
        )

    def _create_academic_splitter(self):

        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,

            # 学术文档增加overlap
            chunk_overlap=max(
                self.chunk_overlap,
                int(self.chunk_size * 0.15)
            ),

            separators=self.academic_separators,

            length_function=len,
            is_separator_regex=False,
        )

    def _create_token_splitter(self):

        return TokenTextSplitter(
            chunk_size=self.chunk_size // 2,
            chunk_overlap=self.chunk_overlap // 2,
            encoding_name="cl100k_base",
        )

    # ====================================================
    # 文档分析
    # ====================================================

    def _analyze_documents(
        self,
        documents: List[Document]
    ) -> Dict:

        lengths = [
            len(doc.page_content)
            for doc in documents
        ]

        total_length = sum(lengths)

        avg_length = (
            total_length / len(lengths)
            if lengths else 0
        )

        return {
            "total_length": total_length,
            "avg_length": avg_length,
            "min_length": min(lengths) if lengths else 0,
            "max_length": max(lengths) if lengths else 0,
        }

    # ====================================================
    # 后处理
    # ====================================================

    def _post_process_splits(
        self,
        splits: List[Document]
    ) -> List[Document]:

        processed = []

        seen = set()

        for i, split in enumerate(splits):

            content = self._clean_text(
                split.page_content
            )

            # 空文本过滤
            if len(content.strip()) < 10:
                continue

            # 简单去重
            content_hash = hash(content[:100])

            if content_hash in seen:
                continue

            seen.add(content_hash)

            metadata = split.metadata.copy()

            metadata.update({
                "split_index": i,
                "split_length": len(content),
                "split_id": f"chunk_{i:06d}",
            })

            processed.append(
                Document(
                    page_content=content,
                    metadata=metadata,
                )
            )

        logger.info(
            f"后处理: {len(splits)} -> {len(processed)}"
        )

        return processed

    # ====================================================
    # 文本清理
    # ====================================================

    def _clean_text(self, text: str) -> str:

        # 多空格
        text = re.sub(r"\s+", " ", text)

        # 多换行
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 页码
        text = re.sub(
            r"^\d+\s*$",
            "",
            text,
            flags=re.MULTILINE,
        )

        # 页眉页脚
        text = re.sub(
            r"^\s*Page \d+\s*$",
            "",
            text,
            flags=re.MULTILINE,
        )

        return text.strip()

    # ====================================================
    # 分割质量检查
    # ====================================================

    def _check_split_quality(
        self,
        splits: List[Document]
    ) -> Dict:

        if not splits:
            return {
                "status": "empty"
            }

        lengths = [
            len(doc.page_content)
            for doc in splits
        ]

        avg_length = sum(lengths) / len(lengths)

        too_small = sum(
            1
            for l in lengths
            if l < self.chunk_size * 0.3
        )

        too_large = sum(
            1
            for l in lengths
            if l > self.chunk_size * 1.5
        )

        return {
            "total_splits": len(splits),
            "avg_length": round(avg_length, 2),
            "min_length": min(lengths),
            "max_length": max(lengths),
            "too_small": too_small,
            "too_large": too_large,
        }


# ====================================================
# 快速分割函数
# ====================================================

def split_documents_quick(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    is_academic: bool = False,
) -> List[Document]:
    """
    快速分割
    """

    splitter = SmartDocumentSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return splitter.split_documents(
        documents,
        is_academic=is_academic,
    )


# ====================================================
# 高级自动分割
# ====================================================

def split_documents_advanced(
    documents: List[Document],
    strategy: str = "auto",
) -> List[Document]:
    """
    自动策略分割

    strategy:
        auto
        academic
        technical
        conversation
    """

    strategies = {
        "academic": {
            "chunk_size": 600,
            "overlap": 80,
        },

        "technical": {
            "chunk_size": 800,
            "overlap": 100,
        },

        "conversation": {
            "chunk_size": 300,
            "overlap": 40,
        },
    }

    # 自动识别
    if strategy == "auto":

        sample_text = " ".join([
            doc.page_content[:500]
            for doc in documents[:3]
        ])

        lower_text = sample_text.lower()

        if any(
            word in lower_text
            for word in [
                "theorem",
                "lemma",
                "proof",
                "定理",
                "证明",
            ]
        ):
            strategy = "academic"
            logger.info("检测到学术文档")

        elif any(
            word in lower_text
            for word in [
                "function",
                "class",
                "api",
                "代码",
            ]
        ):
            strategy = "technical"
            logger.info("检测到技术文档")

        else:
            strategy = "conversation"
            logger.info("使用通用策略")

    params = strategies.get(
        strategy,
        strategies["conversation"]
    )

    splitter = SmartDocumentSplitter(
        chunk_size=params["chunk_size"],
        chunk_overlap=params["overlap"],
    )

    return splitter.split_documents(
        documents,
        is_academic=(strategy == "academic"),
    )


# ====================================================
# 可视化分析
# ====================================================

def visualize_splits(
    splits: List[Document],
    num_examples: int = 3,
):
    """
    可视化查看分割结果
    """

    print("=" * 60)
    print("📊 分割结果分析")
    print("=" * 60)

    print(f"\n总chunk数: {len(splits)}")

    lengths = [
        len(doc.page_content)
        for doc in splits
    ]

    print(f"\n平均长度: {sum(lengths)/len(lengths):.0f}")
    print(f"最小长度: {min(lengths)}")
    print(f"最大长度: {max(lengths)}")

    print("\n示例chunk：")

    step = max(1, len(splits) // num_examples)

    for i in range(
        0,
        min(len(splits), num_examples * step),
        step
    ):

        doc = splits[i]

        print("\n" + "-" * 50)

        print(f"Chunk {i}")
        print(f"长度: {len(doc.page_content)}")

        print("\nmetadata:")
        print(doc.metadata)

        print("\ncontent:")
        print(doc.page_content[:300])
        print("...")


# ====================================================
# 测试入口
# ====================================================

if __name__ == "__main__":

    print("splitter.py 模块测试")

    test_docs = [
        Document(
            page_content="""
            This is a test document.
            It contains multiple sentences.
            用于测试文本分割。
            """,
            metadata={"source": "test"}
        )
    ]

    splits = split_documents_advanced(
        test_docs,
        strategy="auto",
    )

    visualize_splits(splits)


