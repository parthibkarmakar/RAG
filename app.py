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
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL", "openrouter/free"
).strip()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_K = 5
MAX_GENERATION_ATTEMPTS = 2

CONNECT_TIMEOUT = 10
READ_TIMEOUT = 35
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
# ERRORS AND OPENROUTER
# ============================================================

class ModelRequestError(Exception):
    """Readable error for AI provider failures."""


def call_openrouter(
    prompt: str,
    system_prompt: str = "You are a helpful, accurate assistant.",
    temperature: float = 0.1,
    max_tokens: int = 1800,
) -> str:
    """Call OpenRouter with timeouts and limited retries."""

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
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    last_error = "OpenRouter request failed."

    for attempt in range(MAX_API_ATTEMPTS):
        try:
            response = requests.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            )

            if response.ok:
                try:
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]

                    if isinstance(content, list):
                        content = "\n".join(
                            item.get("text", "")
                            for item in content
                            if isinstance(item, dict)
                        )

                    if content and str(content).strip():
                        return str(content).strip()

                    raise ModelRequestError(
                        "OpenRouter returned an empty response."
                    )

                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    raise ModelRequestError(
                        "Could not parse the OpenRouter response."
                    ) from exc

            detail = response.text[:500]
            status = response.status_code

            if status in (429, 500, 502, 503, 504):
                last_error = (
                    f"OpenRouter HTTP {status}: {detail}"
                )

                if attempt < MAX_API_ATTEMPTS - 1:
                    time.sleep(2)
                    continue

                raise ModelRequestError(
                    f"OpenRouter is busy or rate-limited. "
                    f"Please try again shortly. Details: {detail}"
                )

            if status == 404:
                raise ModelRequestError(
                    "The selected OpenRouter model is unavailable. "
                    "Check OPENROUTER_MODEL in .env. Details: "
                    + detail
                )

            if status in (401, 403):
                raise ModelRequestError(
                    f"OpenRouter authentication or access error "
                    f"(HTTP {status}). Check your API key and "
                    f"model access. Details: {detail}"
                )

            raise ModelRequestError(
                f"OpenRouter HTTP {status}: {detail}"
            )

        except requests.Timeout as exc:
            last_error = (
                f"OpenRouter timed out after {READ_TIMEOUT} seconds."
            )

            if attempt < MAX_API_ATTEMPTS - 1:
                time.sleep(2)
                continue

            raise ModelRequestError(last_error) from exc

        except requests.RequestException as exc:
            last_error = f"OpenRouter connection error: {exc}"

            if attempt < MAX_API_ATTEMPTS - 1:
                time.sleep(2)
                continue

            raise ModelRequestError(last_error) from exc

    raise ModelRequestError(last_error)


# ============================================================
# PDF PROCESSING AND VECTOR STORE
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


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
            "No readable text was found. "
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


def retrieve_documents(question: str, search_query: str = ""):
    vectorstore = st.session_state.vectorstore

    if vectorstore is None:
        raise ValueError("Please process a PDF first.")

    queries = [question]

    if search_query and search_query.strip().lower() != question.strip().lower():
        queries.append(search_query.strip())

    results = []
    seen = set()

    for query in queries:
        docs = vectorstore.max_marginal_relevance_search(
            query,
            k=RETRIEVAL_K,
            fetch_k=20,
        )

        if not docs:
            docs = vectorstore.similarity_search(
                query,
                k=RETRIEVAL_K,
            )

        for doc in docs:
            key = (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", 0),
                doc.metadata.get("start_index", -1),
                doc.page_content[:150],
            )

            if key not in seen:
                seen.add(key)
                results.append(doc)

    return results


def format_context(documents) -> str:
    blocks = []

    for index, doc in enumerate(documents, start=1):
        page = int(doc.metadata.get("page", 0)) + 1
        blocks.append(
            f"[Source {index} | Page {page}]\n"
            f"{doc.page_content}"
        )

    return "\n\n---\n\n".join(blocks)


# ============================================================
# CONVERSATION HISTORY
# ============================================================

def format_history(messages, max_messages=6) -> str:
    if not messages:
        return "No previous conversation."

    lines = []

    for message in messages[-max_messages:]:
        role = message.get("role", "user").upper()
        content = message.get("content", "")
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


# ============================================================
# AGENT STATE
# ============================================================

class AgentState(TypedDict, total=False):
    question: str
    history: str
    search_query: str
    documents: List[Any]
    context: str
    answer: str
    verification: str
    feedback: str
    attempt: int
    planner_status: str


# ============================================================
# AGENT 1: PLANNER
# ============================================================

def planner_node(state: AgentState) -> AgentState:
    question = state["question"]
    history = state.get("history", "")

    prompt = f"""
Rewrite the current user question as a standalone search query
for a PDF retrieval system.

Conversation history:
{history}

Current question:
{question}

Preserve important names, dates, and concepts.
Resolve references such as "it" or "that" using the history.
Do not answer the question.
Return only the search query.
""".strip()

    try:
        query = call_openrouter(
            prompt,
            system_prompt=(
                "You are a query-planning assistant for a PDF RAG system."
            ),
            max_tokens=250,
        )

        return {
            "search_query": query or question,
            "planner_status": "Planner completed.",
        }

    except ModelRequestError as exc:
        # Retrieval can continue without a model-generated query.
        return {
            "search_query": question,
            "planner_status": (
                f"Planner unavailable; original question used. {exc}"
            ),
        }


# ============================================================
# AGENT 2: RETRIEVER
# ============================================================

def retriever_node(state: AgentState) -> AgentState:
    documents = retrieve_documents(
        state["question"],
        state.get("search_query", ""),
    )

    return {
        "documents": documents,
        "context": format_context(documents),
    }


# ============================================================
# AGENT 3: ANSWER GENERATOR
# ============================================================

def generator_node(state: AgentState) -> AgentState:
    attempt = state.get("attempt", 0) + 1

    prompt = f"""
Answer the user's question using the retrieved PDF context.

Conversation history:
{state.get("history", "")}

Current question:
{state["question"]}

Retrieved PDF context:
{state.get("context", "")}

Previous verification feedback:
{state.get("feedback", "None")}

Instructions:
- Answer the current question directly.
- Use the PDF context as your primary source.
- Do not invent facts that are not supported by the context.
- If the context is insufficient, explain that clearly.
- Cite relevant page numbers using the page labels above.
- Use conversation history to understand follow-up questions.
""".strip()

    answer = call_openrouter(
        prompt,
        system_prompt=(
            "You are a careful document question-answering assistant. "
            "Prioritize factual accuracy and evidence from the PDF."
        ),
        max_tokens=1800,
    )

    return {
        "answer": answer,
        "attempt": attempt,
        "verification": "",
    }


# ============================================================
# AGENT 4: ANSWER VERIFIER
# ============================================================

def verifier_node(state: AgentState) -> AgentState:
    prompt = f"""
Verify the answer against the retrieved PDF context.

Question:
{state["question"]}

Retrieved context:
{state.get("context", "")}

Answer:
{state["answer"]}

Determine whether the answer addresses the question and is supported
by the context.

Return exactly one of these formats:

PASS
Reason: <brief explanation>

or

REVISE
Reason: <what is missing, incorrect, or unsupported>

A clear answer stating that the document lacks the information can
PASS if the context does not contain the requested information.
""".strip()

    try:
        result = call_openrouter(
            prompt,
            system_prompt=(
                "You are an independent fact-checking verifier. "
                "Be strict about unsupported claims."
            ),
            max_tokens=300,
        )

        first_word = (
            result.split()[0].upper().strip("*:#")
            if result.strip()
            else ""
        )

        if first_word == "PASS":
            return {
                "verification": "PASS",
                "feedback": result,
            }

        if first_word == "REVISE":
            return {
                "verification": "REVISE",
                "feedback": result,
            }

        return {
            "verification": "VERIFICATION_UNAVAILABLE",
            "feedback": "The verifier returned an unexpected response.",
        }

    except ModelRequestError as exc:
        return {
            "verification": "VERIFICATION_UNAVAILABLE",
            "feedback": str(exc),
        }


# ============================================================
# LANGGRAPH WORKFLOW
# ============================================================

def route_after_verification(state: AgentState) -> str:
    if (
        state.get("verification") == "REVISE"
        and state.get("attempt", 0) < MAX_GENERATION_ATTEMPTS
    ):
        return "regenerate"

    return "finish"


@st.cache_resource
def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("generator", generator_node)
    graph.add_node("verifier", verifier_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "generator")
    graph.add_edge("generator", "verifier")

    graph.add_conditional_edges(
        "verifier",
        route_after_verification,
        {
            "regenerate": "generator",
            "finish": END,
        },
    )

    return graph.compile()


def run_agent(question: str, history: str):
    result = build_agent().invoke({
        "question": question,
        "history": history,
        "search_query": question,
        "documents": [],
        "context": "",
        "answer": "",
        "verification": "",
        "feedback": "",
        "attempt": 0,
        "planner_status": "",
    })

    return result


# ============================================================
# STREAMLIT USER INTERFACE
# ============================================================

st.title("📚 Agentic PDF RAG")
st.caption(
    "Upload a PDF and ask questions using retrieval, "
    "AI-generated answers, and independent verification."
)

with st.sidebar:
    st.header("PDF document")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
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
                "Extracting text and creating the vector database..."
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
    st.subheader("AI configuration")

    st.caption(f"Provider: OpenRouter")
    st.caption(f"Model: {OPENROUTER_MODEL}")
    st.caption("Planner, generator, and verifier use OpenRouter.")

    if not OPENROUTER_API_KEY:
        st.error("OPENROUTER_API_KEY is missing from .env.")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Display previous messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("details"):
            details = message["details"]

            with st.expander("Sources and agent details"):
                st.markdown("**Retrieved PDF pages**")

                for source in details.get("sources", []):
                    st.markdown(
                        f"- Page {source['page']}: {source['preview']}"
                    )

                st.markdown(
                    f"**Search query:** {details.get('search_query', '')}"
                )
                st.markdown(
                    f"**Verification:** {details.get('verification', '')}"
                )
                st.markdown(
                    f"**Generation attempts:** {details.get('attempt', 0)}"
                )

                if details.get("planner_status"):
                    st.caption(details["planner_status"])

                if details.get("feedback"):
                    st.caption(details["feedback"])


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
                "Planning, searching, generating, and verifying..."
            ):
                result = run_agent(question, history)

            answer = result.get("answer", "").strip()

            if not answer:
                answer = "The agent did not produce an answer."

            verification = result.get(
                "verification", "VERIFICATION_UNAVAILABLE"
            )

            st.markdown(answer)

            if verification == "PASS":
                st.caption("Answer verification: PASS")
            elif verification == "REVISE":
                st.warning(
                    "The answer did not pass verification after the "
                    "retry limit. Review it carefully."
                )
            else:
                st.warning(
                    "The answer was generated, but independent "
                    "verification was unavailable. Review it carefully."
                )

            sources = []
            seen_pages = set()

            for doc in result.get("documents", []):
                page = int(doc.metadata.get("page", 0)) + 1

                if page not in seen_pages:
                    seen_pages.add(page)
                    sources.append({
                        "page": page,
                        "preview": doc.page_content[:250].replace(
                            "\n", " "
                        ),
                    })

            details = {
                "sources": sources,
                "search_query": result.get("search_query", question),
                "verification": verification,
                "attempt": result.get("attempt", 0),
                "planner_status": result.get("planner_status", ""),
                "feedback": result.get("feedback", ""),
            }

            with st.expander("Sources and agent details"):
                st.markdown("**Retrieved PDF pages**")

                if sources:
                    for source in sources:
                        st.markdown(
                            f"- Page {source['page']}: "
                            f"{source['preview']}"
                        )
                else:
                    st.write("No source chunks were retrieved.")

                st.markdown(
                    f"**Search query:** {details['search_query']}"
                )
                st.markdown(f"**Verification:** {verification}")
                st.markdown(
                    f"**Generation attempts:** {details['attempt']}"
                )

                if details["planner_status"]:
                    st.caption(details["planner_status"])

                if details["feedback"]:
                    st.caption(details["feedback"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "details": details,
            })

        except ModelRequestError as exc:
            error_message = f"Agent failed: {exc}"
            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
            })

        except Exception as exc:
            error_message = (
                f"Unexpected application error: "
                f"{type(exc).__name__}: {exc}"
            )
            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
            })