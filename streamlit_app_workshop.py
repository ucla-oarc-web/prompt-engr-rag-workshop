import streamlit as st
import time
import base64
import json
import urllib.request
import io
import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_core.callbacks import BaseCallbackHandler
from PyPDF2 import PdfReader
from dotenv import load_dotenv

from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_community.chat_models import ChatOpenAI
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader

import streamlit.components.v1 as components


import row_analysis
from web_template import css, bot_template, user_template, hr_sidebar, notice_text, sidebar_about, sidebar_howto

def get_pdf_doc(pdf_file):
    loader = PyPDFLoader(pdf_file)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    return splits


def get_webpage_url(webpage_url):
    print("Loading document from URL...")
    st.markdown(''' :green[Loading document from URL...] ''')
    loader = WebBaseLoader(webpage_url)
    docs = loader.load()
    print("Splitting document into chunks...")
    st.markdown(''' :green[Splitting document into chunks...] ''')
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    return splits



CSV_ROW_WARNING = 2000  # above this, embedding gets slow on laptops without a GPU


def read_csv_file(uploaded_file):
    """Read an uploaded CSV as text columns. Detects the delimiter (comma, semicolon, tab) and falls back to Latin-1."""
    raw = uploaded_file.getvalue()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str, keep_default_na=False)


def get_csv_docs(csv_files):
    """Turn every CSV row into one document of "column: value" lines, so each chunk makes sense on its own."""
    st.markdown(''' :green[Loading CSV rows ...] ''')
    docs = []
    for csv_file in csv_files:
        df = read_csv_file(csv_file)
        for i, row in enumerate(df.itertuples(index=False)):
            row_number = i + 2  # matches the line number in a spreadsheet (line 1 is the header)
            lines = [f"{col}: {val}" for col, val in zip(df.columns, row) if str(val).strip()]
            if lines:
                content = f"Source: {csv_file.name}, row {row_number}\n" + "\n".join(lines)
                docs.append(Document(page_content=content, metadata={"source": csv_file.name, "row": row_number}))
    # Most rows fit in one chunk; very wide rows are split like any other text.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_documents(docs)


def get_pdf_content(documents):
    st.markdown(''' :green[Loading PDF document ...] ''')
    raw_text = ""

    for document in documents:
        pdf_reader = PdfReader(document)
        for page in pdf_reader.pages:
            raw_text += page.extract_text()

    return raw_text


def get_chunks(text):
    st.markdown(''' :green[Splitting document into chunks...] ''')
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    text_chunks = text_splitter.split_text(text)
    return text_chunks


def get_torch_device():
    """Pick the best device for HuggingFace embeddings on this machine (NVIDIA GPU, Apple Silicon, or CPU)."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_embeddings(chunks, embeddings_model):
    start_time = time.time()
    if embeddings_model == "nomic-embed-text":
       model_name = 'nomic-embed-text'
       print('embeddings_model = ', embeddings_model)
       embeddings = OllamaEmbeddings(model=model_name)
    elif embeddings_model == "sentence-transformers/all-mpnet-base-v2":
       print('embeddings_model = ', embeddings_model)
       model_name = "sentence-transformers/all-mpnet-base-v2"
       model_kwargs = {"device": get_torch_device()}
       embeddings = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs)
    else:
       embeddings = OllamaEmbeddings(model=embeddings_model)
     
    vector_storage = FAISS.from_texts(texts=chunks, embedding=embeddings)
    print(f"Embedding time: {time.time() - start_time:.2f} seconds")
    st.write(f"Embedding time: {time.time() - start_time:.2f} seconds")


    return vector_storage

def get_embeddings_docs(chunks, embeddings_model):
    if embeddings_model == "nomic-embed-text":
       print('embeddings_model = ', embeddings_model)
       embeddings = OllamaEmbeddings(model=embeddings_model)
    elif embeddings_model == "sentence-transformers/all-mpnet-base-v2":
       print('embeddings_model = ', embeddings_model)
       model_name = "sentence-transformers/all-mpnet-base-v2"
       model_kwargs = {"device": get_torch_device()}
       embeddings = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs)
    else:
       embeddings = OllamaEmbeddings(model=embeddings_model)
    vector_storage = FAISS.from_documents(chunks, embeddings)

    return vector_storage




FALLBACK_LLM_MODELS = ["llama3", "llama2"]


@st.cache_data(ttl=60, show_spinner=False)
def get_available_models():
    """Return chat models installed in the local Ollama, or a fallback list if Ollama is unreachable."""
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as resp:
            data = json.load(resp)
        models = [m["name"] for m in data.get("models", []) if "embed" not in m["name"]]
        return sorted(models) or FALLBACK_LLM_MODELS
    except Exception as e:
        print("Could not list Ollama models, using fallback list:", e)
        return FALLBACK_LLM_MODELS


def build_conversation(vector_embeddings):
    """Build the chat chain from the current sidebar settings and remember which settings it used."""
    st.session_state.vector_store = vector_embeddings
    st.session_state.active_llm = st.session_state.llm_model
    st.session_state.active_system_prompt = st.session_state.system_prompt
    st.session_state.chat_history = None
    st.session_state.chat_meta = []  # one entry (similarity scores + stats) per bot answer
    st.session_state.conversation = start_conversation(
        vector_embeddings, st.session_state.system_prompt, st.session_state.llm_model
    )


def start_conversation(vector_embeddings, system_prompt, llm_model):
    llm=Ollama(model=llm_model, temperature=0.1)
    memory = ConversationBufferMemory(
        memory_key='chat_history',
        return_messages=True,
        output_key='answer',  # needed because the chain also returns the generated question
    )

    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=f"{system_prompt}\n\nContext: {{context}}\n\nQuestion: {{question}}\n\nAnswer:"
    )

    conversation = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_embeddings.as_retriever(),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt_template},
        return_generated_question=True,  # the (possibly rephrased) question used for retrieval
    )

    return conversation


COMPARE_TOP_K = 4  # same number of chunks the chat retriever uses by default

# System prompt presets for the workshop. Pick one in the sidebar, or compare several in compare mode.
PROMPT_PRESETS = {
    "Helpful and concise": (
        "You are a helpful assistant that answers questions based on the provided documents. "
        "Be concise and accurate in your responses."
    ),
    "Strict: only from context": (
        "Answer the question using ONLY the information in the context. "
        "If the answer is not in the context, reply exactly: \"I don't know based on the provided documents.\" "
        "Do not use outside knowledge."
    ),
    "Cite your sources": (
        "Answer the question using the context. After each claim, quote the exact sentence from the context "
        "that supports it, in quotation marks. If nothing in the context supports an answer, say so."
    ),
    "Explain like I'm 10": (
        "Answer the question using the context, but explain it so a 10-year-old could understand. "
        "Use short sentences, simple words and one everyday example."
    ),
    "Step by step": (
        "Use the context to answer the question. First list the relevant facts from the context as numbered steps, "
        "then give a one-sentence final answer starting with \"Answer:\"."
    ),
    "JSON output": (
        "Use the context to answer the question. Respond with valid JSON only, no other text, in this format: "
        "{\"answer\": \"...\", \"confidence\": \"high | medium | low\", \"supporting_quote\": \"...\"}"
    ),
}
DEFAULT_PRESET = "Helpful and concise"
SIDEBAR_PROMPT_LABEL = "Sidebar prompt (as edited)"

COMPARE_MODELS = "Models"
COMPARE_PROMPTS = "System prompts"
COMPARE_RAG = "With vs without documents"


def build_prompt(system_prompt, context, question):
    """Same prompt format the chat chain uses, so compare mode matches chat mode."""
    return f"{system_prompt}\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"


def build_prompt_without_context(system_prompt, question):
    """The RAG prompt with the retrieved context removed, to show what the model says on its own."""
    return f"{system_prompt}\n\nQuestion: {question}\n\nAnswer:"


def retrieve_with_scores(vector_store, question, k):
    """Return the k nearest chunks (same search the chat retriever does) with their cosine similarity to the question.

    Cosine similarity is 1.0 for identical meaning and near 0 for unrelated text. Typical "good" values depend
    on the embedding model, so compare scores within one embedding model rather than across models.
    """
    query = np.array(vector_store._embed_query(question), dtype=np.float32)
    _, ids = vector_store.index.search(query.reshape(1, -1), k)
    results = []
    for idx in ids[0]:
        if idx == -1:
            continue
        doc = vector_store.docstore.search(vector_store.index_to_docstore_id[idx])
        vec = vector_store.index.reconstruct(int(idx))
        score = float(np.dot(query, vec) / (np.linalg.norm(query) * np.linalg.norm(vec) + 1e-10))
        results.append((doc, score))
    return results


def estimate_tokens(text):
    """Rough token count (about 4 characters per token). Ollama's own prompt count can't be used: it only counts
    the part of the prompt that wasn't already cached, so follow-up questions would look tiny."""
    return max(1, round(len(text) / 4))


def make_stats(generation_info, prompt_text, seconds):
    info = generation_info or {}
    output_tokens = info.get("eval_count")
    eval_seconds = (info.get("eval_duration") or 0) / 1e9
    return {
        "seconds": seconds,
        "prompt_tokens_est": estimate_tokens(prompt_text),
        "output_tokens": output_tokens,
        "tokens_per_sec": output_tokens / eval_seconds if output_tokens and eval_seconds else None,
        "load_seconds": (info.get("load_duration") or 0) / 1e9,
    }


def format_stats(stats):
    parts = [f"{stats['seconds']:.1f} s"]
    if stats.get("load_seconds", 0) >= 0.5:
        parts[0] += f" (incl. {stats['load_seconds']:.1f} s model load)"
    parts.append(f"prompt ≈ {stats['prompt_tokens_est']:,} tokens")
    if stats.get("output_tokens"):
        parts.append(f"{stats['output_tokens']:,} output tokens")
    if stats.get("tokens_per_sec"):
        parts.append(f"{stats['tokens_per_sec']:.1f} tokens/s")
    return " · ".join(parts)


SIMILARITY_HELP = (
    "Cosine similarity between your question and each retrieved chunk, computed by the embedding model "
    "(not the chat model). Look at the gap between scores more than their size: a top score that clearly "
    "stands out means one chunk is a strong match, while scores that are all close together mean nothing "
    "stands out. Each embedding model has its own range (some put almost everything at 0.7 to 0.9), "
    "so only compare scores from the same embedding model."
)


def short_embeddings_name(name):
    return (name or "unknown embeddings").split("/")[-1]


def format_scores(scores, embeddings=None):
    if not scores:
        return ""
    return f"Retrieval similarity ({short_embeddings_name(embeddings)}): " + " · ".join(f"{s:.2f}" for s in scores)


class OllamaStatsHandler(BaseCallbackHandler):
    """Captures Ollama's timing/token info from the last LLM call in a chain (the answer, not the rephrasing)."""

    def __init__(self):
        self.last_info = None

    def on_llm_end(self, response, **kwargs):
        try:
            self.last_info = response.generations[0][0].generation_info
        except (IndexError, AttributeError):
            pass


def answer_with_model(model_name, prompt_text):
    start = time.time()
    try:
        result = Ollama(model=model_name, temperature=0.1).generate([prompt_text])
        generation = result.generations[0][0]
        answer, info = generation.text, generation.generation_info
    except Exception as e:
        answer, info = f"Error from {model_name}: {e}", None
    return answer, make_stats(info, prompt_text, time.time() - start)


def render_result_card(result, key):
    # The "answer-card" key becomes a CSS class (st-key-answer-card-...) used in styles.css to keep the text black.
    with st.container(border=True, key=f"answer-card-{key}"):
        st.markdown(f"#### {result.get('label', result['model'])}")
        details = [result["model"]]
        if not result.get("use_context", True):
            details.append("no documents")
        details.append(format_stats(result["stats"]) if "stats" in result else f"{result['seconds']:.1f} s")
        st.caption(" · ".join(details))
        st.markdown(result["answer"])


def render_comparison(comparison, index):
    results = comparison["results"]
    st.markdown(f"**Question:** {comparison['question']}")
    cols = st.columns(len(results))
    for i, (col, result) in enumerate(zip(cols, results)):
        with col:
            render_result_card(result, key=f"{index}-{i}")

    with_context = [r.get("label", r["model"]) for r in results if r.get("use_context", True)]
    if len(with_context) == len(results):
        context_title = "Retrieved context (identical for every answer)"
    else:
        context_title = "Retrieved context (used only by: " + ", ".join(with_context) + ")"
    scores = comparison.get("scores") or []
    if scores:
        context_title += (
            f" · best similarity {max(scores):.2f} ({short_embeddings_name(comparison.get('embeddings'))})"
        )
    with st.expander(context_title):
        st.caption(SIMILARITY_HELP)
        render_chunks(comparison["context"], scores)

    prompts = {r.get("label", r["model"]): r.get("system_prompt", comparison.get("system_prompt", "")) for r in results}
    with st.expander("System prompt used" if len(set(prompts.values())) == 1 else "System prompts used"):
        if len(set(prompts.values())) == 1:
            st.text(next(iter(prompts.values())))
        else:
            for label, prompt in prompts.items():
                st.markdown(f"**{label}**")
                st.text(prompt)
    st.divider()


def render_chunks(chunks, scores):
    """List retrieved chunks with their similarity scores (used in compare mode and in chat Sources)."""
    for i, chunk in enumerate(chunks, 1):
        score = f" · similarity {scores[i - 1]:.2f}" if i - 1 < len(scores) else ""
        st.markdown(f"**Chunk {i}**{score}")
        st.text(chunk)


def build_variants(compare_by, compare_models, compare_prompts, model, sidebar_prompt):
    """Each variant is one answer column: a label, a model, a system prompt, and whether it gets the documents."""
    if compare_by == COMPARE_MODELS:
        return [{"label": m, "model": m, "system_prompt": sidebar_prompt, "use_context": True} for m in compare_models]
    if compare_by == COMPARE_PROMPTS:
        return [
            {"label": name, "model": model, "use_context": True,
             "system_prompt": sidebar_prompt if name == SIDEBAR_PROMPT_LABEL else PROMPT_PRESETS[name]}
            for name in compare_prompts
        ]
    return [
        {"label": "With documents (RAG)", "model": model, "system_prompt": sidebar_prompt, "use_context": True},
        {"label": "Without documents", "model": model, "system_prompt": sidebar_prompt, "use_context": False},
    ]


def run_comparison(question, variants):
    if st.session_state.get("vector_store") is None:
        st.warning("Add a data source first: click **Add a Data Source** and upload a PDF or enter a URL.")
        return
    if len(variants) < 2:
        st.warning("Pick at least two options to compare in the sidebar.")
        return

    # Retrieve once so every answer that uses the documents sees exactly the same context.
    scored = retrieve_with_scores(st.session_state.vector_store, question, COMPARE_TOP_K)
    chunks = [doc.page_content for doc, _ in scored]
    scores = [score for _, score in scored]
    context = "\n\n".join(chunks)

    st.markdown(f"**Question:** {question}")
    cols = st.columns(len(variants))
    placeholders = []
    for col, variant in zip(cols, variants):
        ph = col.empty()
        ph.caption(f"{variant['label']}: waiting...")
        placeholders.append(ph)

    results = []
    live_index = len(st.session_state.comparisons)
    for i, (col, ph, variant) in enumerate(zip(cols, placeholders, variants)):
        if variant["use_context"]:
            prompt_text = build_prompt(variant["system_prompt"], context, question)
        else:
            prompt_text = build_prompt_without_context(variant["system_prompt"], question)
        ph.empty()
        with col:
            with st.spinner(f"Generating: {variant['label']}..."):
                answer, stats = answer_with_model(variant["model"], prompt_text)
        result = {**variant, "answer": answer, "seconds": stats["seconds"], "stats": stats}
        results.append(result)
        with ph.container():
            render_result_card(result, key=f"{live_index}-{i}")

    st.session_state.comparisons.append(
        {"question": question, "context": chunks, "scores": scores, "results": results,
         "embeddings": st.session_state.get("indexed_embeddings")}
    )
    st.rerun()


def clear_conversation():
    """Start a fresh chat (and drop saved comparisons) but keep the indexed documents."""
    st.session_state.chat_history = None
    st.session_state.chat_meta = []
    st.session_state.comparisons = []
    if st.session_state.get("vector_store") is not None:
        # Rebuilding the chain gives it empty memory, so earlier questions no longer affect answers.
        build_conversation(st.session_state.vector_store)


def get_image_url(image_url):
    file_ = open(image_url, "rb")
    contents = file_.read()
    icon_url = base64.b64encode(contents).decode("utf-8")
    file_.close()
    return icon_url  


def render_chat_history():
    for i, message in enumerate(st.session_state.chat_history or []):
        if i%2 == 0:
            st.write(user_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
        else:
            st.write(bot_template.replace("{{MSG}}", message.content).
                replace("{{IMG1}}", get_image_url('copy-icon.png')).replace("{{IMG2}}", get_image_url('happy-icon.png')).
                replace("{{IMG3}}", get_image_url('sad-icon.png')), unsafe_allow_html=True)
            meta = st.session_state.get("chat_meta", [])
            if i // 2 < len(meta):
                m = meta[i // 2]
                st.caption(f"{m['model']} · {format_stats(m['stats'])}")
                if m.get("scores"):
                    st.caption(format_scores(m["scores"], m.get("embeddings")), help=SIMILARITY_HELP)
                if m.get("chunks"):
                    with st.expander(f"Sources · {len(m['chunks'])} chunks · best similarity {max(m['scores']):.2f}"):
                        searched = m.get("retrieval_question", "")
                        if searched and searched.strip() != m.get("question", "").strip():
                            st.markdown(f"**Searched for:** {searched}")
                            st.caption("Your question was rewritten using the chat history before searching, "
                                       "so follow-up questions like \"what about it?\" still find the right chunks.")
                        else:
                            st.markdown(f"**Searched for:** {searched} *(your question, unchanged)*")
                        render_chunks(m["chunks"], m["scores"])
            #st.download_button("Save to File", message.content, "RAG_Download.txt", key=i) 


def process_query(query_text):
    if st.session_state.get("conversation") is None:
        st.warning("Add a data source first: click **Add a Data Source** and upload a PDF or enter a URL.")
        return

    # Show the question right away while the answer is generated.
    st.write(user_template.replace("{{MSG}}", query_text), unsafe_allow_html=True)
    stats_handler = OllamaStatsHandler()
    with st.spinner(f"Generating answer with {st.session_state.get('active_llm', 'the model')}..."):
        start = time.time()
        response = st.session_state.conversation({'question': query_text}, callbacks=[stats_handler])
        seconds = time.time() - start
    st.session_state.chat_history = response["chat_history"]

    # Re-run the chain's retrieval (same question, same k, same index) to get similarity scores for its chunks,
    # and rebuild the prompt it sent so we can estimate its length.
    retrieval_question = response.get("generated_question") or query_text
    scored = retrieve_with_scores(st.session_state.vector_store, retrieval_question, COMPARE_TOP_K)
    prompt_text = build_prompt(
        st.session_state.active_system_prompt, "\n\n".join(d.page_content for d, _ in scored), retrieval_question
    )
    st.session_state.setdefault("chat_meta", []).append({
        "model": st.session_state.active_llm,
        "scores": [score for _, score in scored],
        "chunks": [doc.page_content for doc, _ in scored],
        "question": query_text,
        "retrieval_question": retrieval_question,
        "embeddings": st.session_state.get("indexed_embeddings"),
        "stats": make_stats(stats_handler.last_info, prompt_text, seconds),
    })
    # Rerun so the full history (including the new answer) is drawn by render_chat_history.
    st.rerun()


def main():

    st.set_page_config(page_title="Chat with PDFs, URLs in Local RAG", page_icon=":books:", layout="wide")

    @st.dialog("Select a Data Source")
    def add_data_source():                    
        webpage_url = st.text_input("Enter Webpage URL", type="default", key="webpage_url")
        add_url_button = st.button("Add URL")
        if add_url_button:
            with st.spinner("Processing..."):
                text_chunks    = get_webpage_url(webpage_url)
                vector_embeddings = get_embeddings_docs(text_chunks, st.session_state.embeddings_model)
                st.session_state.indexed_embeddings = st.session_state.embeddings_model
                st.session_state.csv_tables, st.session_state.row_analysis = None, None
                build_conversation(vector_embeddings)
            st.rerun()
        st.subheader("PDF Documents")
        documents = st.file_uploader(
            "Upload your PDF files and and Click Run PDF", type=["pdf"], accept_multiple_files=True
        )
        if st.button("Run PDF"):
            with st.spinner("Processing..."):
                extracted_text = get_pdf_content(documents)
                text_chunks = get_chunks(extracted_text)
                vector_embeddings = get_embeddings(text_chunks, st.session_state.embeddings_model)
                st.session_state.indexed_embeddings = st.session_state.embeddings_model
                st.session_state.csv_tables, st.session_state.row_analysis = None, None
                build_conversation(vector_embeddings)
            st.rerun()    

        st.subheader("CSV Files")
        csv_files = st.file_uploader(
            "Upload your CSV files and Click Run CSV", type=["csv"], accept_multiple_files=True, key="csv_files"
        )
        st.caption(
            "Each row becomes one searchable chunk. Good for looking up specific rows "
            "(e.g. \"What is the price of the Zorblax 9?\"). Not suited to totals, averages or counts: "
            "only a few rows are retrieved per question."
        )
        if csv_files:
            try:
                row_count = sum(len(read_csv_file(f)) for f in csv_files)
                st.caption(f"{row_count:,} rows in {len(csv_files)} file(s).")
                if row_count > CSV_ROW_WARNING:
                    st.warning(f"{row_count:,} rows may take several minutes to embed. "
                               "Consider a smaller sample for a live demo.")
            except Exception as e:
                st.error(f"Could not read the CSV: {e}")
        if st.button("Run CSV"):
            if not csv_files:
                st.warning("Choose at least one CSV file first.")
            else:
                with st.spinner("Processing..."):
                    csv_docs = get_csv_docs(csv_files)
                    if not csv_docs:
                        st.warning("No rows with data were found in the CSV.")
                    else:
                        vector_embeddings = get_embeddings_docs(csv_docs, st.session_state.embeddings_model)
                        st.session_state.indexed_embeddings = st.session_state.embeddings_model
                        # Keep the full tables for "Analyze all rows" (RAG only ever sees a few rows).
                        st.session_state.csv_tables = [(f.name, read_csv_file(f)) for f in csv_files]
                        st.session_state.row_analysis = None
                        build_conversation(vector_embeddings)
                if csv_docs:
                    st.rerun()


    col_add, col_clear, _ = st.columns([1, 1, 4])
    with col_add:
        add_source_button = st.button("Add a Data Source", width="stretch")
    with col_clear:
        has_conversation = bool(st.session_state.get("chat_history") or st.session_state.get("comparisons"))
        st.button(
            "Clear conversation",
            on_click=clear_conversation,
            disabled=not has_conversation,
            width="stretch",
            help="Clears the chat and saved comparisons. Your uploaded documents are kept.",
        )
    if add_source_button:
            add_data_source()  

    with open('styles.css') as f:
        CSS = f.read() 

    st.markdown(f'<style>{CSS}</style>', unsafe_allow_html=True)

    st.write(css, unsafe_allow_html=True)

    st.sidebar.subheader('Models and Embeddings')
    available_models = get_available_models()
    default_index = next(
        (i for i, name in enumerate(available_models) if name.split(":")[0] == "llama3"), 0
    )
    llm_model = st.sidebar.selectbox(
        "Select Model",
        options=available_models,
        index=default_index,
        help="Models installed in your local Ollama. Switching keeps your documents but starts a new chat.",
    )
    st.session_state["llm_model"] = llm_model

    compare_mode = st.sidebar.toggle(
        "Compare answers",
        help="Ask one question and see several answers side by side: from different models, "
             "different system prompts, or with and without your documents.",
    )
    compare_by, compare_models, compare_prompts = None, [], []
    if compare_mode:
        compare_by = st.sidebar.radio("Compare", [COMPARE_MODELS, COMPARE_PROMPTS, COMPARE_RAG])
        if compare_by == COMPARE_MODELS:
            compare_models = st.sidebar.multiselect(
                "Models to compare",
                options=available_models,
                default=[llm_model] + [m for m in available_models if m != llm_model][:1],
                max_selections=4,
            )
        elif compare_by == COMPARE_PROMPTS:
            compare_prompts = st.sidebar.multiselect(
                "Prompts to compare",
                options=list(PROMPT_PRESETS) + [SIDEBAR_PROMPT_LABEL],
                default=[DEFAULT_PRESET, "Strict: only from context"],
                max_selections=4,
                help=f"Each prompt is sent to {llm_model} with the same retrieved context.",
            )
            st.sidebar.caption(f"All prompts use the model: {llm_model}")
        else:
            st.sidebar.caption(
                f"Asks {llm_model} the same question twice, with the sidebar system prompt: "
                "once with the retrieved document chunks and once without them."
            )

    embeddings_model = st.sidebar.selectbox(
        "Select Embeddings",
        options=["sentence-transformers/all-mpnet-base-v2", "nomic-embed-text", "llama3"],
        help="When you change the embeddings model, the documents will need to be added again.",
    )
    st.session_state["embeddings_model"] = embeddings_model

    # Embeddings only apply when documents are indexed, so show what the current documents use.
    indexed_embeddings = st.session_state.get("indexed_embeddings")
    if indexed_embeddings and indexed_embeddings != embeddings_model:
        st.sidebar.warning(
            f"Your documents are indexed with **{indexed_embeddings}**. "
            f"Re-add your data source to use **{embeddings_model}**."
        )
    elif indexed_embeddings:
        st.sidebar.caption(f"Documents indexed with: {indexed_embeddings}")

    st.sidebar.write(hr_sidebar, unsafe_allow_html=True)
    st.sidebar.subheader('System Prompt')
    if "system_prompt_text" not in st.session_state:
        st.session_state.system_prompt_text = PROMPT_PRESETS[DEFAULT_PRESET]

    def apply_preset():
        st.session_state.system_prompt_text = PROMPT_PRESETS[st.session_state.prompt_preset]

    st.sidebar.selectbox(
        "Start from a preset",
        options=list(PROMPT_PRESETS),
        key="prompt_preset",
        on_change=apply_preset,
        help="Fills the box below with a ready-made prompt. You can then edit it.",
    )
    system_prompt = st.sidebar.text_area(
        "Customize the assistant's behavior:",
        key="system_prompt_text",
        height=350,
        help="This prompt guides how the assistant responds to your questions."
    )
    if compare_mode and compare_by == COMPARE_PROMPTS:
        if SIDEBAR_PROMPT_LABEL in compare_prompts:
            st.sidebar.caption(f"In this mode, this prompt is used only by the *{SIDEBAR_PROMPT_LABEL}* column.")
        else:
            st.sidebar.caption(
                f"Not used in this mode unless *{SIDEBAR_PROMPT_LABEL}* is selected above in *Prompts to compare*."
            )
    st.session_state["system_prompt"] = system_prompt

    # Rebuild the chain (reusing the existing vector store) when the model or system prompt changes.
    if st.session_state.get("vector_store") is not None and (
        st.session_state.get("active_llm") != llm_model
        or st.session_state.get("active_system_prompt") != system_prompt
    ):
        print("Settings changed, rebuilding conversation with", llm_model)
        build_conversation(st.session_state.vector_store)

    if st.session_state.get("active_llm") and not compare_mode:
        st.caption(f"Answering with: **{st.session_state.active_llm}**")

    def clear_cache():
        keys = list(st.session_state.keys())
        for key in keys:
            st.session_state.pop(key)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    if "comparisons" not in st.session_state:
        st.session_state.comparisons = []

    # "Analyze all rows" follows the sidebar: when comparing models, every selected model labels every row.
    if compare_mode and compare_by == COMPARE_MODELS and len(compare_models) >= 2:
        row_analysis.render_panel(compare_models)
    else:
        row_analysis.render_panel([llm_model])

    if compare_mode:
        compare_summary = {
            COMPARE_MODELS: ", ".join(compare_models) or "no models selected",
            COMPARE_PROMPTS: f"{llm_model} with " + (", ".join(compare_prompts) or "no prompts selected"),
            COMPARE_RAG: llm_model,
        }[compare_by]
        st.caption(f"Chat questions compare {compare_by.lower()}: {compare_summary}")
        for index, comparison in enumerate(st.session_state.comparisons):
            render_comparison(comparison, index)
    else:
        render_chat_history()

    # chat_input clears after each submit, so a question is only sent once (not on every rerun).
    placeholder = "Ask a question to compare answers" if compare_mode else "Ask a question about your documents"
    query = st.chat_input(placeholder)

    if query:
        if compare_mode:
            variants = build_variants(compare_by, compare_models, compare_prompts, llm_model, system_prompt)
            run_comparison(query, variants)
        else:
            process_query(query)

    st.write(notice_text, unsafe_allow_html=True)
     
    st.sidebar.write(hr_sidebar, unsafe_allow_html=True)    


if __name__ == "__main__":
    main()