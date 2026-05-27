"""
indexing_pipeline.py
====================================================

RAG 知识库构建流水线

功能：
1. 加载文档
2. 文档切分
3. Embedding向量化
4. 写入Chroma数据库
5. 自动统计
6. 自动根据Embedding模型命名Collection
7. 每个Embedding模型独立persist_dir
8. 提供统一API

适用于：
- WebUI
- FastAPI
- LangGraph
- Notebook
- CLI

====================================================
"""

import logging

from pathlib import Path
from typing import Dict

# 文档加载
from document_loader import (
    load_documents_from_directory
)

# 文档切分
from splitter import (
    split_documents_advanced
)

# 向量数据库
from vector_store import (
    create_vector_store,
    get_default_collection_name,
    get_default_persist_dir,
)

# ====================================================
# 日志
# ====================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ====================================================
# 主Pipeline
# ====================================================

class IndexingPipeline:
    """
    RAG索引构建流水线
    """

    def __init__(
        self,

        # 文档目录
        document_dir: str = "./file",

        # embedding模型
        embedding_model: str = "bge-large-zh",

        # 向量库存储目录
        persist_dir: str = None,

        # collection名称
        collection_name: str = None,

        # CPU/GPU
        device: str = "cpu",

        # OCR
        use_ocr: bool = True,
    ):

        self.document_dir = Path(document_dir)

        self.embedding_model = embedding_model

        self.device = device

        self.use_ocr = use_ocr

        # =================================================
        # 自动persist_dir
        # =================================================

        if persist_dir is None:

            persist_dir = get_default_persist_dir(
                embedding_model
            )

            logger.info(
                f"自动Persist目录: "
                f"{persist_dir}"
            )

        self.persist_dir = persist_dir

        # =================================================
        # 自动collection_name
        # =================================================

        if collection_name is None:

            collection_name = (
                get_default_collection_name(
                    embedding_model
                )
            )

            logger.info(
                f"自动Collection名称: "
                f"{collection_name}"
            )

        self.collection_name = collection_name

    # ====================================================
    # 主入口
    # ====================================================

    def run(
        self,

        # chunk大小
        chunk_size: int = 500,

        # overlap
        chunk_overlap: int = 50,

        # 自动策略
        split_strategy: str = "auto",
    ) -> Dict:

        logger.info("=" * 60)
        logger.info("开始构建RAG知识库")
        logger.info("=" * 60)

        logger.info(
            f"Embedding模型: {self.embedding_model}"
        )

        logger.info(
            f"Persist目录: {self.persist_dir}"
        )

        logger.info(
            f"Collection名称: {self.collection_name}"
        )

        # ------------------------------------------------
        # STEP 1 加载文档
        # ------------------------------------------------

        logger.info("STEP 1: 加载文档")

        documents = load_documents_from_directory(
            directory_path=str(self.document_dir),
            use_ocr=self.use_ocr,
            verbose=True,
        )

        if not documents:

            logger.warning("没有加载到任何文档")

            return {
                "status": "failed",
                "reason": "no_documents",
            }

        logger.info(
            f"成功加载 {len(documents)} 个文档"
        )

        # ------------------------------------------------
        # STEP 2 文档切分
        # ------------------------------------------------

        logger.info("STEP 2: 文档切分")

        splits = split_documents_advanced(
            documents,
            strategy=split_strategy,
        )

        if not splits:

            logger.warning("文档切分失败")

            return {
                "status": "failed",
                "reason": "split_failed",
            }

        logger.info(
            f"成功切分 {len(splits)} 个chunks"
        )

        # ------------------------------------------------
        # STEP 3 向量化
        # ------------------------------------------------

        logger.info("STEP 3: 创建向量数据库")

        manager = create_vector_store(
            documents=splits,

            model_name=self.embedding_model,

            persist_dir=self.persist_dir,

            collection_name=self.collection_name,

            device=self.device,
        )

        # ------------------------------------------------
        # STEP 4 统计
        # ------------------------------------------------

        stats = manager.get_stats()

        logger.info("=" * 60)
        logger.info("知识库构建完成")
        logger.info("=" * 60)

        logger.info(
            f"向量数量: {stats['document_count']}"
        )

        logger.info(
            f"数据库目录: {stats['persist_dir']}"
        )

        logger.info(
            f"Collection: {stats['collection_name']}"
        )

        # 返回统计
        return {
            "status": "success",

            "documents": len(documents),

            "chunks": len(splits),

            "vector_count": stats["document_count"],

            "persist_dir": self.persist_dir,

            "collection_name": self.collection_name,

            "embedding_model": self.embedding_model,
        }


# ====================================================
# 快速API
# ====================================================

def build_knowledge_base(
    document_dir: str = "./file",

    embedding_model: str = "bge-large-zh",

    persist_dir: str = None,

    collection_name: str = None,

    device: str = "cpu",
):
    """
    一键构建知识库
    """

    pipeline = IndexingPipeline(
        document_dir=document_dir,

        embedding_model=embedding_model,

        persist_dir=persist_dir,

        collection_name=collection_name,

        device=device,
    )

    return pipeline.run()


# ====================================================
# CLI测试
# ====================================================

if __name__ == "__main__":

    print("=" * 60)
    print("indexing_pipeline.py")
    print("=" * 60)

    result = build_knowledge_base(
        document_dir="./file",

        embedding_model="m3e-base",

        device="cpu",
    )

    print("\n结果：")

    for k, v in result.items():
        print(f"{k}: {v}")