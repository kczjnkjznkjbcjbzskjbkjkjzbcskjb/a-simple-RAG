"""
RAG_webui.py
====================================================

基于 Streamlit 的 Flexi-RAG WebUI + Cache

====================================================
"""

import streamlit as st

# ====================================================
# 本地模块
# ====================================================

from indexing_pipeline import (
    build_knowledge_base
)

from vector_store import (
    load_vector_store,
    sanitize_collection_name,
    get_persist_dir,
)

from Flexi_RAG import (
    FlexiRAG
)

from cache_manager import (
    save_config,
    load_config,
    save_chat_history,
    load_chat_history,
    clear_cache,
)

# ====================================================
# 页面设置
# ====================================================

st.set_page_config(
    page_title="Flexi RAG",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Flexi-RAG WebUI")

st.markdown("""
支持：

- PDF / TXT / MD / DOCX
- 多Embedding模型
- 自动Collection
- 持久化向量库
- 自动恢复会话
""")

# ====================================================
# Session State
# ====================================================

if "rag" not in st.session_state:
    st.session_state.rag = None

if "vectorstore_loaded" not in st.session_state:
    st.session_state.vectorstore_loaded = False

if "messages" not in st.session_state:
    st.session_state.messages = []

# ====================================================
# Embedding模型列表
# ====================================================

EMBEDDING_MODELS = [
    "bge-large-zh",
    "bge-small-zh",
    "m3e-base",
    "openai-small",
    "openai-large",
]

# ====================================================
# 自动恢复缓存（核心）
# ====================================================

cached = load_config()

if cached and not st.session_state.vectorstore_loaded:

    try:

        vectorstore_manager = load_vector_store(

            model_name=cached["embedding_model"],
            persist_dir=cached["persist_dir"],
            collection_name=cached["collection_name"],
            device=cached["device"],
        )

        rag = FlexiRAG(
            vectorstore_manager=vectorstore_manager,
            model_name="deepseek-chat",
            temperature=0.1,
        )

        st.session_state.rag = rag
        st.session_state.vectorstore_loaded = True

        st.session_state.current_embedding = cached["embedding_model"]
        st.session_state.current_collection = cached["collection_name"]
        st.session_state.current_persist_dir = cached["persist_dir"]

        # 恢复聊天记录
        st.session_state.messages = load_chat_history()

        st.success("🔄 已自动恢复上次会话")

    except Exception as e:
        st.warning(f"自动恢复失败: {e}")

# ====================================================
# Sidebar
# ====================================================

with st.sidebar:

    st.header("⚙️ 配置")

    document_dir = st.text_input(
        "文档目录路径",
        value="./file"
    )

    st.subheader("🧠 Embedding模型")

    embedding_model = st.selectbox(
        "选择Embedding模型",
        EMBEDDING_MODELS,
        index=0,
    )

    custom_embedding_model = st.text_input(
        "自定义Embedding模型",
        value=""
    )

    if custom_embedding_model.strip():
        embedding_model = custom_embedding_model.strip()

    st.info(f"当前模型：{embedding_model}")

    # =================================================
    # 自动生成路径
    # =================================================

    auto_persist_dir = get_persist_dir(embedding_model)

    persist_dir = st.text_input(
        "向量库存储目录",
        value=auto_persist_dir
    )

    auto_collection_name = sanitize_collection_name(embedding_model)

    collection_name = st.text_input(
        "Collection名称",
        value=auto_collection_name
    )

    st.success(f"""
自动配置：

Persist:
{persist_dir}

Collection:
{collection_name}
""")

    device = st.selectbox("Device", ["cpu", "cuda"], 0)

    use_ocr = st.checkbox("OCR", False)

    st.divider()

    # =================================================
    # 构建知识库
    # =================================================

    if st.button("🚀 构建知识库", use_container_width=True):

        with st.spinner("构建中..."):

            try:

                result = build_knowledge_base(
                    document_dir=document_dir,
                    embedding_model=embedding_model,
                    persist_dir=persist_dir,
                    collection_name=collection_name,
                    device=device,
                )

                # 保存配置（关键）
                save_config({
                    "embedding_model": embedding_model,
                    "persist_dir": persist_dir,
                    "collection_name": collection_name,
                    "device": device,
                })

                st.success("构建成功！")
                st.json(result)

            except Exception as e:
                st.error(f"构建失败: {e}")

    # =================================================
    # 加载RAG
    # =================================================

    if st.button("📦 加载RAG系统", use_container_width=True):

        with st.spinner("加载中..."):

            try:

                vectorstore_manager = load_vector_store(

                    model_name=embedding_model,
                    persist_dir=persist_dir,
                    collection_name=collection_name,
                    device=device,
                )

                rag = FlexiRAG(
                    vectorstore_manager=vectorstore_manager,
                    model_name="deepseek-chat",
                    temperature=0.1,
                )

                st.session_state.rag = rag
                st.session_state.vectorstore_loaded = True

                st.session_state.current_embedding = embedding_model
                st.session_state.current_collection = collection_name
                st.session_state.current_persist_dir = persist_dir

                st.success("RAG加载成功！")

            except Exception as e:
                st.error(f"加载失败: {e}")

    st.divider()

    # =================================================
    # 当前状态
    # =================================================

    st.subheader("📊 当前状态")

    if st.session_state.vectorstore_loaded:

        st.success("已加载")

        st.code(st.session_state.current_embedding)
        st.code(st.session_state.current_collection)
        st.code(st.session_state.current_persist_dir)

    else:
        st.warning("未加载")

    # =================================================
    # 清空缓存
    # =================================================

    if st.button("🗑️ 清空聊天记录 + 缓存"):

        st.session_state.messages = []

        if st.session_state.rag:
            st.session_state.rag.clear_history()

        clear_cache()

        st.success("缓存已清空")

# ====================================================
# Chat UI
# ====================================================

st.header("💬 RAG 对话")

if not st.session_state.vectorstore_loaded:

    st.info("请先加载RAG系统")

else:

    # =================================================
    # history
    # =================================================

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):

            st.markdown(msg["content"])

            if msg["role"] == "assistant" and "sources" in msg:

                with st.expander("📚 Sources"):

                    for i, s in enumerate(msg["sources"]):

                        st.markdown(f"""
### Source {i+1}

- file: `{s.get("filename")}`
- page: `{s.get("page")}`
- path: `{s.get("source")}`
""")

    # =================================================
    # input
    # =================================================

    question = st.chat_input("请输入问题...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        save_chat_history(st.session_state.messages)

        with st.chat_message("user"):
            st.markdown(question)

        history_text = "\n".join(
            f'{m["role"]}: {m["content"]}'
            for m in st.session_state.messages[-6:]
        )

        enhanced_question = f"""
历史对话：
{history_text}

当前问题：
{question}
"""

        with st.chat_message("assistant"):

            with st.spinner("思考中..."):

                result = st.session_state.rag.ask(enhanced_question)

                answer = result["answer"]
                sources = result["sources"]
                complexity = result["complexity"]

                st.markdown(answer)

                with st.expander("复杂度"):
                    st.info(complexity)

                if sources:

                    with st.expander("Sources"):

                        for i, s in enumerate(sources):

                            st.markdown(f"""
### Source {i+1}

- file: `{s.get("filename")}`
- page: `{s.get("page")}`
- path: `{s.get("source")}`
""")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

                save_chat_history(st.session_state.messages)