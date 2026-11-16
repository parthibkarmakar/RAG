import os
import tempfile
import time
from typing import TypedDict, List, Any

import requests
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langgraph.graph import StateGraph, START, END


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

# This router returned a successful text response in your test.
# It automatically selects an available free model.
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "openrouter/free",
).strip()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_K = 5

CONNECT_TIMEOUT = 10
READ_TIMEOUT = 45
MAX_API_ATTEMPTS = 2

st.set_page_config(
    page_title="Agentic PDF RAG",
    page_icon="📚",
    layout="wide",
)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "document_stats" not in st.session_state:
    st.session_state.document_stats = {}


# ============================================================
# API ERROR
# ============================================================

class ModelRequestError(Exception):
    """Readable errors from OpenRouter."""


# ============================================================
# WORKING LLM: OPENROUTER
# ============================================================

def call_llm(prompt: str) -> str:
    """Generate a response using OpenRouter, with bounded retries."""

    if not OPENROUTER_API_KEY:
        raise ModelRequestError(
            "OPENROUTER_API_KEY is missing from your .env file."
        )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "X-Title": "Agentic PDF RAG",
    }

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful PDF question-answering assistant. "
                    "Answer using the supplied document context. "
                    "Do not invent document facts. If the context is "
                    "insufficient, explain what is missing."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0.1,
        "max_tokens": 1800,
    }

    for attempt in range(MAX_API_ATTEMPTS):
        try:
            response = requests.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            )

        except requests.Timeout as exc:
            if attempt < MAX_API_ATTEMPTS - 1:
                time.sleep(2)
                continue

            raise ModelRequestError(
                f"OpenRouter timed out after {READ_TIMEOUT} seconds."
            ) from exc

        except requests.RequestException as exc:
            if attempt < MAX_API_ATTEMPTS - 1:
                time.sleep(2)
                continue

            raise ModelRequestError(
                f"OpenRouter connection error: {exc}"
            ) from exc

        if not response.ok:
            status = response.status_code
            detail = response.text[:700]

            if status in (429, 500, 502, 503, 504):
                if attempt < MAX_API_ATTEMPTS - 1:
                    time.sleep(2)
                    continue

                raise ModelRequestError(
                    f"OpenRouter HTTP {status}: {detail}"
                )

            if status == 404:
                raise ModelRequestError(
                    "The selected model is unavailable. Check "
                    "OPENROUTER_MODEL in .env. Details: " + detail
                )

            if status in (401, 403):
                raise ModelRequestError(
                    f"OpenRouter authentication/access error "
                    f"(HTTP {status}): {detail}"
                )

            raise ModelRequestError(
                f"OpenRouter HTTP {status}: {detail}"
            )

        try:
            data = response.json()
            choices = data.get("choices", [])

            if not choices:
                raise ModelRequestError(
                    "OpenRouter returned no answer choices."
                )

            message = choices[0].get("message", {})
            content = message.get("content")

            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                )

            if content and str(content).strip():
                return str(content).strip()

            raise ModelRequestError(
                "The selected model returned no text content. "
                f"Model: {data.get('model', 'unknown')}; "
                f"finish reason: {choices[0].get('finish_reason')}."
            )

        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ModelRequestError(
                "Could not parse the OpenRouter response."
            ) from exc

    raise ModelRequestError("OpenRouter request failed after retries.")


# ============================================================
# EMBEDDINGS
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ============================================================
# PDF PROCESSING
# ============================================================

def build_vectorstore(uploaded_file):
    if uploaded_file is None:
        raise ValueError("Please upload a PDF first.")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf",
        ) as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        pages = PyPDFLoader(temp_path).load()

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    pages = [
        page for page in pages
        if page.page_content and page.page_content.strip()
    ]

    if not pages:
        raise ValueError(
            "No readable text was found in the PDF. "
            "Scanned PDFs may require OCR."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    chunks = splitter.split_documents(pages)

    if not chunks:
        raise ValueError("No text chunks were created.")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name="pdf_rag",
    )

    return vectorstore, len(pages), len(chunks)


# ============================================================
# PDF RETRIEVAL
# ============================================================

def retrieve_documents(question: str):
    vectorstore = st.session_state.vectorstore

    if vectorstore is None:
        raise ValueError("Please process a PDF first.")

    documents = vectorstore.max_marginal_relevance_search(
        question,
        k=RETRIEVAL_K,
        fetch_k=20,
    )

    if not documents:
        documents = vectorstore.similarity_search(
            question,
            k=RETRIEVAL_K,
        )

    return documents


def format_context(documents) -> str:
    blocks = []

    for index, doc in enumerate(documents, start=1):
        page_number = int(doc.metadata.get("page", 0)) + 1

        blocks.append(
            f"[Source {index} | Page {page_number}]\n"
            f"{doc.page_content}"
        )

    return "\n\n---\n\n".join(blocks)


# ============================================================
# CONVERSATION HISTORY
# ============================================================

def format_history(messages, max_messages=6):
    lines = []

    for message in messages[-max_messages:]:
        role = message.get("role", "user").upper()
        content = message.get("content", "")
        lines.append(f"{role}: {content}")

    return "\n".join(lines) if lines else "No previous conversation."


# ============================================================
# LANGGRAPH STATE
# ============================================================

class AgentState(TypedDict, total=False):
    question: str
    history: str
    documents: List[Any]
    context: str
    answer: str


# ============================================================
# RETRIEVER NODE
# ============================================================

def retriever_node(state: AgentState) -> AgentState:
    documents = retrieve_documents(state["question"])

    return {
        "documents": documents,
        "context": format_context(documents),
    }


# ============================================================
# ANSWER GENERATION NODE
# ============================================================

def generator_node(state: AgentState) -> AgentState:
    prompt = f"""
Answer the user's question using the supplied PDF context.

Recent conversation:
{state.get("history", "No previous conversation.")}

Current question:
{state["question"]}

Retrieved PDF context:
{state.get("context", "")}

Instructions:
1. Answer the question directly and clearly.
2. Use the PDF context as your primary source of information.
3. Do not invent facts or claim the PDF says something unsupported.
4. If the answer cannot be found in the context, explain that.
5. Cite relevant page numbers using the source labels.
6. Use conversation history to understand follow-up questions.
7. Do not perform a separate verification or review stage.
""".strip()

    answer = call_llm(prompt)

    return {"answer": answer}


# ============================================================
# SIMPLE LANGGRAPH WORKFLOW
# Question -> Retrieval -> Answer
# ============================================================

@st.cache_resource
def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("retriever", retriever_node)
    graph.add_node("generator", generator_node)

    graph.add_edge(START, "retriever")
    graph.add_edge("retriever", "generator")
    graph.add_edge("generator", END)

    return graph.compile()


def run_agent(question: str, history: str):
    return build_agent().invoke({
        "question": question,
        "history": history,
        "documents": [],
        "context": "",
        "answer": "",
    })


# ============================================================
# STREAMLIT UI
# ============================================================

st.title("📚 Agentic PDF RAG")

st.caption(
    "Upload a PDF, retrieve relevant passages, and ask questions. "
    "Answers are generated directly without a separate verifier."
)

with st.sidebar:
    st.header("PDF document")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
    )

    if st.button(
        "Process PDF",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    ):
        try:
            with st.spinner(
                "Extracting PDF text and creating the search index..."
            ):
                vectorstore, page_count, chunk_count = (
                    build_vectorstore(uploaded_file)
                )

                st.session_state.vectorstore = vectorstore
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.document_stats = {
                    "pages": page_count,
                    "chunks": chunk_count,
                }

                st.session_state.messages = []

            st.success("PDF processed successfully.")

        except Exception as exc:
            st.error(f"PDF processing failed: {exc}")

    if st.session_state.vectorstore is not None:
        st.success(f"Active PDF: {st.session_state.pdf_name}")

        stats = st.session_state.document_stats

        st.caption(
            f"Pages: {stats.get('pages', 0)} | "
            f"Chunks: {stats.get('chunks', 0)}"
        )

    st.divider()

    st.subheader("LLM configuration")
    st.caption("Provider: OpenRouter")
    st.caption(f"Configured model: {OPENROUTER_MODEL}")
    st.caption("Workflow: Retrieval → Answer generation")

    if not OPENROUTER_API_KEY:
        st.error("OPENROUTER_API_KEY is missing from .env.")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ============================================================
# DISPLAY CONVERSATION
# ============================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            sources = message.get("sources", [])

            if sources:
                with st.expander("Retrieved PDF sources"):
                    for source in sources:
                        st.markdown(
                            f"**Page {source['page']}**\n\n"
                            f"{source['preview']}"
                        )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about your PDF...",
    disabled=st.session_state.vectorstore is None,
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    history = format_history(
        st.session_state.messages[:-1],
        max_messages=6,
    )

    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Searching the PDF and generating your answer..."
            ):
                result = run_agent(question, history)

            answer = result.get("answer", "").strip()

            if not answer:
                answer = "The model returned an empty answer."

            st.markdown(answer)

            sources = []
            seen_pages = set()

            for doc in result.get("documents", []):
                page_number = int(doc.metadata.get("page", 0)) + 1

                if page_number not in seen_pages:
                    seen_pages.add(page_number)

                    sources.append({
                        "page": page_number,
                        "preview": doc.page_content[:300].replace(
                            "\n", " "
                        ),
                    })

            with st.expander("Retrieved PDF sources"):
                if sources:
                    for source in sources:
                        st.markdown(
                            f"**Page {source['page']}**\n\n"
                            f"{source['preview']}"
                        )
                else:
                    st.write("No source passages were retrieved.")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

        except ModelRequestError as exc:
            error_message = f"LLM request failed: {exc}"
            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "sources": [],
            })

        except Exception as exc:
            error_message = (
                f"Application error: {type(exc).__name__}: {exc}"
            )
            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "sources": [],
            })