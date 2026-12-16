"""Chat with your PDF - a tiny Streamlit app powered by the Groq API (free tier)."""
import io
import re

import streamlit as st
from groq import Groq
from pypdf import PdfReader

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")

# ---------------------------------------------------------------------------
# 1. API key: read from Streamlit secrets (never hard-code it in the code!)
# ---------------------------------------------------------------------------
try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:  # secrets file missing or key not set
    api_key = None

if not api_key:
    st.warning(
        "🔑 The Groq API key is missing. Add `GROQ_API_KEY` to your Streamlit "
        "secrets (see the README), then reload this page."
    )
    st.stop()  # stop here so the rest of the app does not run

client = Groq(api_key=api_key)

# ---------------------------------------------------------------------------
# 2. Helper functions
# ---------------------------------------------------------------------------
# Groq also hosts speech, text-to-speech and safety models. They can't chat,
# so we hide any model whose name contains one of these words.
NOT_CHAT_WORDS = ("whisper", "tts", "guard", "orpheus", "playai", "embed")


@st.cache_data(ttl=3600, show_spinner="Loading models from Groq...")
def get_chat_models(_client):
    """Ask Groq which models exist right now (cached for 1 hour)."""
    models = _client.models.list().data
    ids = [
        m.id
        for m in models
        if getattr(m, "active", True)
        and not any(word in m.id.lower() for word in NOT_CHAT_WORDS)
    ]
    return sorted(ids)


@st.cache_data(show_spinner="Reading your PDF...")
def read_pdf(file_bytes):
    """Return a list of (page_number, text) for every page in the PDF."""
    reader = PdfReader(io.BytesIO(file_bytes))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def make_chunks(pages, size, overlap):
    """Cut each page into small pieces so we only send the useful parts.
    Neighbouring pieces share `overlap` characters so no sentence is lost."""
    chunks = []
    step = max(size - overlap, 1)  # how far we move forward each time
    for page_number, text in pages:
        text = " ".join(text.split())  # tidy up whitespace
        for start in range(0, len(text), step):
            chunks.append((page_number, text[start:start + size]))
    return chunks


def words(text):
    """Lower-case words longer than 2 letters (used for simple keyword search)."""
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}


def find_relevant_chunks(question, chunks, top_k):
    """Pick the chunks that share the most words with the question."""
    q_words = words(question)
    ranked = sorted(chunks, key=lambda c: len(q_words & words(c[1])), reverse=True)
    best = [c for c in ranked[:top_k] if q_words & words(c[1])]
    if not best:  # no keyword match (e.g. "summarize this"): use the start
        best = chunks[:top_k]
    return sorted(best, key=lambda c: c[0])  # keep page order


SYSTEM_PROMPT = (
    "You answer questions using ONLY the PDF excerpts provided by the user. "
    "Each excerpt starts with its page number like [Page 3]. "
    "Always mention the page number(s) you used, for example (Page 3). "
    "If the answer is not in the excerpts, reply exactly: "
    "\"I couldn't find the answer to that in the PDF.\" "
    "Never use outside knowledge and never guess."
)

# ---------------------------------------------------------------------------
# 3. Sidebar: model picker + PDF upload
# ---------------------------------------------------------------------------
with st.sidebar:
    try:
        model_list = get_chat_models(client)
    except Exception as err:
        st.error(f"Could not load models from Groq. Check your API key.\n\n{err}")
        st.stop()
    uploaded = st.file_uploader("Upload a PDF", type="pdf")
    st.subheader("Settings")
    model = st.selectbox("Model", model_list)
    # Low = factual and consistent, high = more creative (and more likely to stray)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    # How many pieces of the PDF are sent to the model for each question
    top_k = st.slider("Chunks retrieved per question", 1, 10, 5)
    # How long each piece is, and how much neighbouring pieces overlap
    chunk_size = st.slider("Chunk size (characters)", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk overlap (characters)", 0, 400, 200, 50)

if uploaded is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# ---------------------------------------------------------------------------
# 4. Read the PDF (and show a friendly message if we can't)
# ---------------------------------------------------------------------------
try:
    pages = read_pdf(uploaded.getvalue())
except Exception:
    st.error("😕 I couldn't open this PDF. It may be damaged or password-protected.")
    st.stop()

if not any(text.strip() for _, text in pages):
    st.error(
        "😕 This PDF has no readable text. It is probably a scanned image. "
        "Please upload a PDF with selectable text."
    )
    st.stop()

chunks = make_chunks(pages, chunk_size, chunk_overlap)
st.sidebar.success(f"Loaded {len(pages)} pages.")

# Start a fresh chat whenever a different PDF is uploaded
file_id = (uploaded.name, uploaded.size)
if st.session_state.get("file_id") != file_id:
    st.session_state.file_id = file_id
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# 5. Chat
# ---------------------------------------------------------------------------
# Show earlier messages (Streamlit re-runs the script on every interaction)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your PDF")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    # Build the excerpts we send to the model
    relevant = find_relevant_chunks(question, chunks, top_k)
    excerpts = "\n\n".join(f"[Page {num}]\n{text}" for num, text in relevant)

    # Messages = rules + last few chat turns + the new question with excerpts
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += st.session_state.messages[-6:]
    messages.append(
        {"role": "user", "content": f"PDF excerpts:\n{excerpts}\n\nQuestion: {question}"}
    )

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                reply = client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature
                ).choices[0].message.content
        except Exception as err:  # e.g. rate limit on the free tier
            reply = f"⚠️ Groq returned an error. Try again or pick another model.\n\n`{err}`"
        st.markdown(reply)

    # Save the plain question (without excerpts) and the answer in the history
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": reply})
