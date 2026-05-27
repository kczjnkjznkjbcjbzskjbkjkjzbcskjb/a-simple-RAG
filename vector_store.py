"""
vector_store.py

向量数据库模块
支持：

1. OpenAI Embedding
2. BGE 中文Embedding
3. HuggingFace Embedding
4. Chroma 向量数据库
5. 相似度检索
6. 持久化存储
7. 自动Collection命名
8. 每个Embedding模型独立数据库目录

适用于：
- RAG
- LangGraph
- Agent
- PDF问答
"""

import logging
import re

from pathlib import Path
from typing import List

from tqdm import tqdm

# LangChain
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# Chroma
from langchain_community.vectorstores import Chroma

# Embeddings
from langchain_openai import OpenAIEmbeddings

from langchain_community.embeddings import (
    HuggingFaceEmbeddings,
    HuggingFaceBgeEmbeddings,
)

# =========================================================
# 日志
# =========================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# =========================================================
# 工具函数
# =========================================================

def sanitize_collection_name(
    model_name: str
) -> str:
    """
    自动生成collection_name

    例如：

    m3e-base
        ->
    rag_m3e_base

    bge-large-zh
        ->
    rag_bge_large_zh
    """

    clean_name = re.sub(
        r"[^a-zA-Z0-9_]",
        "_",
        model_name
    )

    return f"rag_{clean_name}"


def get_persist_dir(
    model_name: str,
    base_dir: str = "./chroma_db",
) -> str:
    """
    每个Embedding模型独立persist_dir

    例如：

    ./chroma_db/m3e-base

    ./chroma_db/bge-large-zh
    """

    return str(
        Path(base_dir) / model_name
    )


# =========================================================
# 兼容旧API
# =========================================================

def get_default_collection_name(
    model_name: str
) -> str:
    """
    对外统一API：
    自动生成collection_name
    """

    return sanitize_collection_name(
        model_name
    )


def get_default_persist_dir(
    model_name: str,
    base_dir: str = "./chroma_db",
) -> str:
    """
    对外统一API：
    自动生成persist_dir
    """

    return get_persist_dir(
        model_name,
        base_dir
    )


# =========================================================
# Embedding 工厂
# =========================================================

class EmbeddingFactory:
    """
    Embedding模型工厂
    """

    MODELS = {

        # OpenAI
        "openai-small": {
            "type": "openai",
            "model_name": "text-embedding-3-small",
            "description": "OpenAI 小型Embedding"
        },

        "openai-large": {
            "type": "openai",
            "model_name": "text-embedding-3-large",
            "description": "OpenAI 大型Embedding"
        },

        # BGE 中文
        "bge-small-zh": {
            "type": "bge",
            "model_name": "BAAI/bge-small-zh-v1.5",
            "description": "BGE 中文小模型"
        },

        "bge-large-zh": {
            "type": "bge",
            "model_name": "BAAI/bge-large-zh-v1.5",
            "description": "BGE 中文大模型"
        },

        # 通用
        "m3e-base": {
            "type": "hf",
            "model_name": "moka-ai/m3e-base",
            "description": "中英双语Embedding"
        },
    }

    @classmethod
    def create_embeddings(
        cls,
        model_name: str = "bge-large-zh",
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> Embeddings:

        if model_name not in cls.MODELS:

            raise ValueError(
                f"未知模型: {model_name}\n"
                f"可选模型: {list(cls.MODELS.keys())}"
            )

        config = cls.MODELS[model_name]

        logger.info(
            f"加载Embedding模型: {model_name}"
        )

        # =================================================
        # OpenAI
        # =================================================

        if config["type"] == "openai":

            return OpenAIEmbeddings(
                model=config["model_name"]
            )

        # =================================================
        # BGE
        # =================================================

        elif config["type"] == "bge":

            return HuggingFaceBgeEmbeddings(
                model_name=config["model_name"],

                model_kwargs={
                    "device": device
                },

                encode_kwargs={
                    "normalize_embeddings":
                    normalize_embeddings
                },
            )

        # =================================================
        # HuggingFace
        # =================================================

        else:

            return HuggingFaceEmbeddings(
                model_name=config["model_name"],

                model_kwargs={
                    "device": device
                },

                encode_kwargs={
                    "normalize_embeddings":
                    normalize_embeddings
                },
            )

    @classmethod
    def list_models(cls):

        print("=" * 60)
        print("可用Embedding模型")
        print("=" * 60)

        for key, value in cls.MODELS.items():

            print(f"\n模型名称: {key}")
            print(f"模型路径: {value['model_name']}")
            print(f"说明: {value['description']}")


# =========================================================
# 向量数据库管理器
# =========================================================

class VectorStoreManager:

    def __init__(
        self,
        embedding_model: Embeddings,

        persist_dir: str,

        collection_name: str,
    ):

        self.embedding_model = embedding_model

        self.persist_dir = Path(persist_dir)

        self.collection_name = collection_name

        self.vectorstore = None

        self.persist_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # =====================================================
    # 创建向量数据库
    # =====================================================

    def create_vector_store(
        self,
        documents: List[Document],
        batch_size: int = 100,
    ):

        if not documents:
            raise ValueError("documents为空")

        logger.info("=" * 60)
        logger.info("开始创建向量数据库")
        logger.info("=" * 60)

        logger.info(
            f"Collection: {self.collection_name}"
        )

        logger.info(
            f"Persist Dir: {self.persist_dir}"
        )

        # =================================================
        # 创建Chroma
        # =================================================

        self.vectorstore = Chroma(
            embedding_function=self.embedding_model,

            persist_directory=str(
                self.persist_dir
            ),

            collection_name=self.collection_name,
        )

        # =================================================
        # 分批写入
        # =================================================

        for i in tqdm(
            range(0, len(documents), batch_size),
            desc="向量化文档"
        ):

            batch_docs = documents[
                i:i + batch_size
            ]

            self.vectorstore.add_documents(
                batch_docs
            )

        logger.info("=" * 60)
        logger.info("向量数据库创建完成")
        logger.info("=" * 60)

        logger.info(
            f"当前向量数量: "
            f"{self.vectorstore._collection.count()}"
        )

        logger.info(
            f"数据库路径: "
            f"{self.persist_dir.absolute()}"
        )

        return self.vectorstore

    # =====================================================
    # 加载已有数据库
    # =====================================================

    def load_vector_store(self):

        logger.info("=" * 60)
        logger.info("加载已有向量数据库")
        logger.info("=" * 60)

        logger.info(
            f"Collection: {self.collection_name}"
        )

        logger.info(
            f"Persist Dir: {self.persist_dir}"
        )

        self.vectorstore = Chroma(
            embedding_function=self.embedding_model,

            persist_directory=str(
                self.persist_dir
            ),

            collection_name=self.collection_name,
        )

        count = (
            self.vectorstore
            ._collection
            .count()
        )

        logger.info(
            f"加载完成，共 {count} 个向量"
        )

        return self.vectorstore

    # =====================================================
    # 相似度搜索
    # =====================================================

    def similarity_search(
        self,
        query: str,
        k: int = 4,
    ) -> List[Document]:

        if self.vectorstore is None:

            raise ValueError(
                "请先创建或加载向量数据库"
            )

        return self.vectorstore.similarity_search(
            query=query,
            k=k,
        )

    # =====================================================
    # 带分数搜索
    # =====================================================

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ):

        if self.vectorstore is None:

            raise ValueError(
                "请先创建或加载向量数据库"
            )

        return (
            self.vectorstore
            .similarity_search_with_relevance_scores(
                query=query,
                k=k,
            )
        )

    # =====================================================
    # 打印搜索结果
    # =====================================================

    def pretty_print_search(
        self,
        query: str,
        k: int = 4,
    ):

        results = (
            self.similarity_search_with_score(
                query=query,
                k=k,
            )
        )

        print("\n" + "=" * 60)
        print(f"Query: {query}")
        print("=" * 60)

        for i, (doc, score) in enumerate(results):

            print(f"\nResult {i+1}")

            print(f"Score: {score:.4f}")

            if doc.metadata:

                filename = doc.metadata.get(
                    "filename",
                    "Unknown"
                )

                page = doc.metadata.get(
                    "page",
                    "N/A"
                )

                print(f"File: {filename}")

                print(f"Page: {page}")

            print("\nContent:")

            print(doc.page_content[:300])

    # =====================================================
    # 获取数据库统计
    # =====================================================

    def get_stats(self):

        if self.vectorstore is None:

            return {
                "status": "未加载"
            }

        count = (
            self.vectorstore
            ._collection
            .count()
        )

        return {

            "collection_name":
                self.collection_name,

            "persist_dir":
                str(self.persist_dir),

            "document_count":
                count,
        }

    # =====================================================
    # 删除Collection
    # =====================================================

    def delete_collection(self):

        if self.vectorstore:

            self.vectorstore.delete_collection()

            logger.info("Collection已删除")


# =========================================================
# 一站式创建函数
# =========================================================

def create_vector_store(
    documents: List[Document],

    model_name: str = "bge-large-zh",

    persist_dir: str = None,

    collection_name: str = None,

    device: str = "cpu",
):

    # =====================================================
    # 自动生成collection_name
    # =====================================================

    if collection_name is None:

        collection_name = (
            sanitize_collection_name(
                model_name
            )
        )

    # =====================================================
    # 自动生成persist_dir
    # =====================================================

    if persist_dir is None:

        persist_dir = get_persist_dir(
            model_name
        )

    logger.info("=" * 60)
    logger.info("创建向量数据库")
    logger.info("=" * 60)

    logger.info(
        f"Embedding Model: {model_name}"
    )

    logger.info(
        f"Collection Name: {collection_name}"
    )

    logger.info(
        f"Persist Dir: {persist_dir}"
    )

    # =====================================================
    # 创建Embedding
    # =====================================================

    embedding_model = (
        EmbeddingFactory.create_embeddings(
            model_name=model_name,
            device=device,
        )
    )

    # =====================================================
    # 创建Manager
    # =====================================================

    manager = VectorStoreManager(
        embedding_model=embedding_model,

        persist_dir=persist_dir,

        collection_name=collection_name,
    )

    # =====================================================
    # 创建数据库
    # =====================================================

    manager.create_vector_store(
        documents
    )

    return manager


# =========================================================
# 加载已有数据库
# =========================================================

def load_vector_store(
    model_name: str = "bge-large-zh",

    persist_dir: str = None,

    collection_name: str = None,

    device: str = "cpu",
):

    # =====================================================
    # 自动生成collection_name
    # =====================================================

    if collection_name is None:

        collection_name = (
            sanitize_collection_name(
                model_name
            )
        )

    # =====================================================
    # 自动生成persist_dir
    # =====================================================

    if persist_dir is None:

        persist_dir = get_persist_dir(
            model_name
        )

    logger.info("=" * 60)
    logger.info("加载向量数据库")
    logger.info("=" * 60)

    logger.info(
        f"Embedding Model: {model_name}"
    )

    logger.info(
        f"Collection Name: {collection_name}"
    )

    logger.info(
        f"Persist Dir: {persist_dir}"
    )

    # =====================================================
    # 创建Embedding
    # =====================================================

    embedding_model = (
        EmbeddingFactory.create_embeddings(
            model_name=model_name,
            device=device,
        )
    )

    # =====================================================
    # 创建Manager
    # =====================================================

    manager = VectorStoreManager(
        embedding_model=embedding_model,

        persist_dir=persist_dir,

        collection_name=collection_name,
    )

    # =====================================================
    # 加载数据库
    # =====================================================

    manager.load_vector_store()

    return manager


# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("vector_store.py 测试")
    print("=" * 60)

    EmbeddingFactory.list_models()

    print("\n")

    print("=" * 60)
    print("自动Collection测试")
    print("=" * 60)

    print(
        sanitize_collection_name(
            "m3e-base"
        )
    )

    print(
        sanitize_collection_name(
            "bge-large-zh"
        )
    )

    print("\n")

    print("=" * 60)
    print("自动Persist目录测试")
    print("=" * 60)

    print(
        get_persist_dir(
            "m3e-base"
        )
    )

    print(
        get_persist_dir(
            "bge-large-zh"
        )
    )