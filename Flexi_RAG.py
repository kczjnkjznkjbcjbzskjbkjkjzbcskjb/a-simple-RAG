"""
Flexi_RAG.py
=========================================================

高级生成式 RAG 系统（Generative RAG）

新增功能：

1. Query Translation
2. Query Rewrite
3. Query Expansion
4. Hybrid Retrieval
5. Cross-lingual Retrieval
6. Synonym Expansion
7. Keyword + Semantic Hybrid Search
8. Retrieval Penalty Mechanism
9. 自动根据 embedding model 生成 collection_name
10. 每个 embedding model 独立 persist_dir

=========================================================
"""

import os
import re
import logging

from typing import (
    TypedDict,
    List,
    Dict,
    Optional,
    Any,
)

from enum import Enum

from dotenv import load_dotenv
from openai import OpenAI

# LangGraph
from langgraph.graph import (
    StateGraph,
    END,
)

# LangChain
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    BaseMessage,
)

from langchain_core.language_models import (
    BaseChatModel
)

from langchain_core.outputs import (
    ChatResult,
    ChatGeneration,
)

# =========================================================
# Local
# =========================================================

from vector_store import (
    VectorStoreManager,
    load_vector_store,
    sanitize_collection_name,
    get_persist_dir,
)

# =========================================================
# Logging
# =========================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

load_dotenv()

# =========================================================
# DeepSeek Wrapper
# =========================================================

class DeepSeekChatModel(BaseChatModel):

    model_name: str = "deepseek-chat"

    temperature: float = 0.1

    max_tokens: int = 4096

    _client: Any = None

    def __init__(
        self,
        model_name="deepseek-chat",
        temperature=0.1,
        max_tokens=4096,
        api_key=None,
        base_url=None,
        **kwargs
    ):

        super().__init__(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

        api_key = api_key or os.getenv(
            "DEEPSEEK_API_KEY"
        )

        base_url = base_url or os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com"
        )

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

    @property
    def _llm_type(self):
        return "deepseek"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop=None,
        run_manager=None,
        **kwargs,
    ):

        openai_messages = []

        for msg in messages:

            if isinstance(msg, HumanMessage):
                role = "user"

            elif isinstance(msg, AIMessage):
                role = "assistant"

            else:
                role = "user"

            openai_messages.append({
                "role": role,
                "content": str(msg.content)
            })

        try:

            response = (
                self._client.chat.completions.create(
                    model=self.model_name,
                    messages=openai_messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            )

            content = (
                response
                .choices[0]
                .message
                .content
            )

            ai_message = AIMessage(
                content=content
            )

            generation = ChatGeneration(
                message=ai_message
            )

            return ChatResult(
                generations=[generation]
            )

        except Exception as e:

            logger.error(f"LLM Error: {e}")

            ai_message = AIMessage(
                content=f"LLM Error: {str(e)}"
            )

            generation = ChatGeneration(
                message=ai_message
            )

            return ChatResult(
                generations=[generation]
            )

    def invoke(self, prompt: str):

        messages = [
            HumanMessage(content=prompt)
        ]

        result = self._generate(messages)

        return result.generations[0].message


# =========================================================
# Query Complexity
# =========================================================

class QueryComplexity(str, Enum):

    SIMPLE = "simple"

    MEDIUM = "medium"

    COMPLEX = "complex"


# =========================================================
# RAG State
# =========================================================

class RAGState(TypedDict):

    question: str

    rewritten_queries: List[str]

    complexity: str

    sub_questions: List[str]

    retrieved_docs: List[str]

    retrieved_metadata: List[Dict]

    doc_scores: List[float]

    iteration: int

    max_iterations: int

    need_more_info: bool

    final_answer: str

    sources: List[Dict]

    chat_history: List[Dict]

    error: Optional[str]


# =========================================================
# Utils
# =========================================================

def safe_llm_invoke(
    llm,
    prompt,
    default=""
):

    try:

        response = llm.invoke(prompt)

        if hasattr(response, "content"):
            return response.content

        return str(response)

    except Exception as e:

        logger.error(f"LLM invoke failed: {e}")

        return default


# =========================================================
# Query Rewrite Node
# =========================================================

def create_query_rewrite_node(llm):

    def rewrite(state: RAGState):

        question = state["question"]

        prompt = f"""
You are an expert retrieval engineer.

Your tasks:

1. Detect the user's language.
2. Detect the likely language of the knowledge base.
3. Translate the query into the best retrieval language.
4. Rewrite the query for retrieval optimization.
5. Expand the query with:
   - synonyms
   - abbreviations
   - academic terminology
   - alternative phrasings
   - related concepts
6. Generate multilingual retrieval queries.
7. Optimize for:
   - semantic retrieval
   - keyword retrieval
   - textbook retrieval
   - academic retrieval
8. Generate diverse retrieval-friendly search queries.

IMPORTANT:
- Return ONLY queries.
- One query per line.
- No numbering.
- No explanations.

User Query:
{question}
"""

        response = safe_llm_invoke(
            llm,
            prompt,
            question
        )

        rewritten_queries = []

        for line in response.split("\n"):

            line = line.strip()

            if len(line) > 2:
                rewritten_queries.append(line)

        rewritten_queries = list(
            dict.fromkeys(rewritten_queries)
        )[:5]

        if not rewritten_queries:
            rewritten_queries = [question]

        logger.info("=" * 60)
        logger.info("Query Rewrite")
        logger.info("=" * 60)

        for q in rewritten_queries:
            logger.info(q)

        state["rewritten_queries"] = rewritten_queries

        return state

    return rewrite


# =========================================================
# Analyze Node
# =========================================================

def create_analyze_node(llm):

    def analyze(state: RAGState):

        question = state["question"]

        prompt = f"""
Analyze the complexity.

Question:
{question}

ONLY RETURN:
SIMPLE
MEDIUM
COMPLEX
"""

        response = safe_llm_invoke(
            llm,
            prompt,
            "MEDIUM"
        )

        response = response.upper()

        if "COMPLEX" in response:
            complexity = "complex"

        elif "SIMPLE" in response:
            complexity = "simple"

        else:
            complexity = "medium"

        state["complexity"] = complexity

        state["iteration"] = 0

        state["max_iterations"] = 3

        return state

    return analyze


# =========================================================
# Decompose Node
# =========================================================

def create_decompose_node(llm):

    def decompose(state: RAGState):

        question = state["question"]

        if state["complexity"] == "simple":

            state["sub_questions"] = [question]

            return state

        prompt = f"""
Break the question into smaller questions.

Question:
{question}

One sub-question per line.
"""

        response = safe_llm_invoke(
            llm,
            prompt,
            question
        )

        sub_questions = []

        for line in response.split("\n"):

            line = (
                line
                .strip("-• ")
                .strip()
            )

            if len(line) > 5:
                sub_questions.append(line)

        if not sub_questions:
            sub_questions = [question]

        state["sub_questions"] = sub_questions

        return state

    return decompose


# =========================================================
# Hybrid Retrieval
# =========================================================

def keyword_overlap_score(
    query: str,
    text: str
):

    query_words = set(
        re.findall(r"\w+", query.lower())
    )

    text_words = set(
        re.findall(r"\w+", text.lower())
    )

    if not query_words:
        return 0.0

    overlap = len(
        query_words & text_words
    )

    return overlap / len(query_words)


# =========================================================
# Retrieve Node
# =========================================================

def create_retrieve_node(vectorstore):

    def retrieve(state: RAGState):

        all_results = []

        rewritten_queries = state.get(
            "rewritten_queries",
            []
        )

        if not rewritten_queries:
            rewritten_queries = [
                state["question"]
            ]

        for q in rewritten_queries:

            try:

                results = (
                    vectorstore
                    .similarity_search_with_relevance_scores(
                        q,
                        k=10
                    )
                )

                for doc, semantic_score in results:

                    content = doc.page_content

                    keyword_score = (
                        keyword_overlap_score(
                            q,
                            content
                        )
                    )

                    penalty = 0.0

                    if len(content) < 100:
                        penalty += 0.10

                    hybrid_score = (
                        0.75 * semantic_score
                        + 0.25 * keyword_score
                        - penalty
                    )

                    all_results.append({
                        "doc": doc,
                        "score": hybrid_score,
                        "semantic_score": semantic_score,
                        "keyword_score": keyword_score,
                    })

            except Exception as e:

                logger.error(
                    f"Retrieve Error: {e}"
                )

        all_results = sorted(
            all_results,
            key=lambda x: x["score"],
            reverse=True
        )

        unique_docs = []
        used = set()

        for item in all_results:

            content = item["doc"].page_content[:200]

            if content in used:
                continue

            used.add(content)

            unique_docs.append(item)

        retrieved_docs = []
        retrieved_metadata = []
        doc_scores = []

        for item in unique_docs[:10]:

            if item["score"] < 0.10:
                continue

            retrieved_docs.append(
                item["doc"].page_content
            )

            retrieved_metadata.append(
                item["doc"].metadata
            )

            doc_scores.append(
                item["score"]
            )

        logger.info("=" * 60)
        logger.info("Hybrid Retrieval Results")
        logger.info("=" * 60)

        for i, score in enumerate(doc_scores[:5]):

            logger.info(
                f"Top {i+1}: {score:.4f}"
            )

        state["retrieved_docs"] = retrieved_docs

        state["retrieved_metadata"] = retrieved_metadata

        state["doc_scores"] = doc_scores

        return state

    return retrieve


# =========================================================
# Evaluate Node
# =========================================================

def evaluate_node(state: RAGState):

    docs = state["retrieved_docs"]

    scores = state["doc_scores"]

    if len(docs) == 0:

        state["need_more_info"] = False

        return state

    max_score = max(scores)

    if max_score < 0.20:

        state["need_more_info"] = False

    else:

        state["need_more_info"] = False

    return state


# =========================================================
# Generate Node
# =========================================================

def create_generate_node(llm):

    def generate(state: RAGState):

        question = state["question"]

        docs = state["retrieved_docs"]

        metadata = state["retrieved_metadata"]

        chat_history = state.get(
            "chat_history",
            []
        )

        if not docs:

            state["final_answer"] = (
                "未检索到相关知识。"
            )

            return state

        context = ""

        for i, doc in enumerate(docs[:8]):

            compressed_doc = doc[:1500]

            context += f"""

[Document {i+1}]

{compressed_doc}

"""

        history_text = ""

        for h in chat_history[-5:]:

            history_text += f"""

User:
{h["question"]}

Assistant:
{h["answer"]}

"""

        prompt = f"""
You are an advanced academic RAG assistant.

You must answer based on retrieved materials.

Requirements:

1. Synthesize information.
2. Explain concepts clearly.
3. Avoid copying raw text.
4. Use academic language.
5. Give structured answers.
6. If evidence is weak, say so.

------------------------------------------------

Conversation History:

{history_text}

------------------------------------------------

Retrieved Documents:

{context}

------------------------------------------------

User Question:

{question}

------------------------------------------------

Generate a high-quality answer.
"""

        answer = safe_llm_invoke(
            llm,
            prompt,
            "生成失败"
        )

        state["final_answer"] = answer

        sources = []

        used = set()

        for meta in metadata[:5]:

            key = (
                meta.get("filename"),
                meta.get("page")
            )

            if key in used:
                continue

            used.add(key)

            sources.append({
                "filename": meta.get(
                    "filename"
                ),
                "page": meta.get(
                    "page"
                ),
                "source": meta.get(
                    "source"
                ),
            })

        state["sources"] = sources

        state["chat_history"].append({
            "question": question,
            "answer": answer,
        })

        return state

    return generate


# =========================================================
# Refine Node
# =========================================================

def refine_node(state: RAGState):

    state["iteration"] += 1

    return state


# =========================================================
# Router
# =========================================================

def route_complexity(state: RAGState):

    if state["complexity"] == "simple":
        return "retrieve"

    return "decompose"


def route_sufficiency(state: RAGState):

    if state["need_more_info"]:
        return "refine"

    return "generate"


# =========================================================
# Build Graph
# =========================================================

def build_flexi_rag(
    vectorstore,
    llm=None
):

    if llm is None:
        llm = DeepSeekChatModel()

    workflow = StateGraph(RAGState)

    workflow.add_node(
        "rewrite",
        create_query_rewrite_node(llm)
    )

    workflow.add_node(
        "analyze",
        create_analyze_node(llm)
    )

    workflow.add_node(
        "decompose",
        create_decompose_node(llm)
    )

    workflow.add_node(
        "retrieve",
        create_retrieve_node(vectorstore)
    )

    workflow.add_node(
        "evaluate",
        evaluate_node
    )

    workflow.add_node(
        "generate",
        create_generate_node(llm)
    )

    workflow.add_node(
        "refine",
        refine_node
    )

    workflow.set_entry_point("rewrite")

    workflow.add_edge(
        "rewrite",
        "analyze"
    )

    workflow.add_conditional_edges(
        "analyze",
        route_complexity,
        {
            "retrieve": "retrieve",
            "decompose": "decompose",
        }
    )

    workflow.add_edge(
        "decompose",
        "retrieve"
    )

    workflow.add_edge(
        "retrieve",
        "evaluate"
    )

    workflow.add_conditional_edges(
        "evaluate",
        route_sufficiency,
        {
            "generate": "generate",
            "refine": "refine",
        }
    )

    workflow.add_edge(
        "refine",
        "retrieve"
    )

    workflow.add_edge(
        "generate",
        END
    )

    app = workflow.compile()

    return app


# =========================================================
# FlexiRAG
# =========================================================

class FlexiRAG:

    def __init__(
        self,
        vectorstore_manager: VectorStoreManager,
        model_name="deepseek-chat",
        temperature=0.1,
    ):

        self.vectorstore_manager = (
            vectorstore_manager
        )

        self.chat_history = []

        self.llm = DeepSeekChatModel(
            model_name=model_name,
            temperature=temperature,
        )

        self.app = build_flexi_rag(
            vectorstore=(
                vectorstore_manager.vectorstore
            ),
            llm=self.llm,
        )

    def ask(self, question: str):

        initial_state = {

            "question": question,

            "rewritten_queries": [],

            "complexity": "",

            "sub_questions": [],

            "retrieved_docs": [],

            "retrieved_metadata": [],

            "doc_scores": [],

            "iteration": 0,

            "max_iterations": 3,

            "need_more_info": False,

            "final_answer": "",

            "sources": [],

            "chat_history": self.chat_history,

            "error": None,
        }

        result = self.app.invoke(
            initial_state
        )

        self.chat_history = result[
            "chat_history"
        ]

        return {

            "answer": result["final_answer"],

            "sources": result["sources"],

            "complexity": result["complexity"],
        }

    def clear_history(self):

        self.chat_history = []


# =========================================================
# Quick Start
# =========================================================

def quick_start(

    embedding_model: str = "m3e-base",

    llm_model: str = "deepseek-chat",

    device: str = "cpu",
):

    # =====================================================
    # 自动生成 collection_name
    # =====================================================

    collection_name = (
        sanitize_collection_name(
            embedding_model
        )
    )

    # =====================================================
    # 自动生成 persist_dir
    # =====================================================

    persist_dir = get_persist_dir(
        embedding_model
    )

    logger.info("=" * 60)
    logger.info("FlexiRAG Quick Start")
    logger.info("=" * 60)

    logger.info(
        f"Embedding Model: {embedding_model}"
    )

    logger.info(
        f"Collection Name: {collection_name}"
    )

    logger.info(
        f"Persist Dir: {persist_dir}"
    )

    # =====================================================
    # 加载向量数据库
    # =====================================================

    store = load_vector_store(

        model_name=embedding_model,

        persist_dir=persist_dir,

        collection_name=collection_name,

        device=device,
    )

    rag = FlexiRAG(
        vectorstore_manager=store,
        model_name=llm_model,
    )

    return rag


# =========================================================
# Test
# =========================================================

if __name__ == "__main__":

    rag = quick_start(

        embedding_model="m3e-base",

        llm_model="deepseek-chat",

        device="cpu",
    )

    while True:

        q = input("\n用户: ")

        if q.lower() == "exit":
            break

        result = rag.ask(q)

        print("\n" + "=" * 60)

        print("回答:\n")

        print(result["answer"])

        print("\nSources:")

        for s in result["sources"]:

            print(
                f"- {s.get('filename')} "
                f"| page={s.get('page')}"
            )