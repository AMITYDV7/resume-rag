import time

import streamlit as st

from embedding import create_embeddings
from langchain_chroma import Chroma
from rag import answer_question


def answer_question(query, vector_store):
    retrieved_docs = vector_store.similarity_search(query)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    answer = str(ask_llm(context, query))

    return answer, retrieved_docs


# ---------- Page config (must be the first Streamlit call) ----------
st.set_page_config(
    page_title="Amit AI ",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- ChatGPT-style theme ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

:root {
    --bg: #212121;
    --sidebar: #171717;
    --surface: #2f2f2f;
    --surface-hover: #3a3a3a;
    --border: rgba(255, 255, 255, 0.10);
    --text: #ececec;
    --muted: #9b9b9b;
    --accent: #10a37f;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}

.stApp { background: var(--bg); color: var(--text); }

/* Hide Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
[data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }

/* Centered, narrow reading column like ChatGPT */
.block-container {
    max-width: 780px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }

.sb-brand {
    display: flex; align-items: center; gap: 10px;
    font-weight: 600; font-size: 1.05rem; color: var(--text);
    margin-bottom: 1rem;
}
.sb-brand .logo {
    width: 30px; height: 30px; border-radius: 8px;
    background: var(--accent);
    display: grid; place-items: center; font-size: 1rem;
}
.sb-label {
    color: var(--muted); font-size: 0.72rem; font-weight: 500;
    letter-spacing: 0.06em; text-transform: uppercase;
    margin: 1.2rem 0 0.4rem 0.2rem;
}

/* All buttons: subtle, ChatGPT-like */
.stButton > button {
    width: 100%;
    background: transparent;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.6rem 0.9rem;
    text-align: left;
    font-size: 0.9rem;
    font-weight: 400;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.stButton > button:hover {
    background: var(--surface-hover);
    border-color: rgba(255, 255, 255, 0.2);
    color: var(--text);
}
.stButton > button:focus:not(:active) { border-color: var(--accent); color: var(--text); }

/* ---------- Welcome screen ---------- */
.hero {
    text-align: center;
    margin: 14vh 0 2rem 0;
}
.hero h1 {
    font-size: 2rem; font-weight: 600; color: var(--text);
    margin: 0; padding: 0;
}
.hero p { color: var(--muted); margin-top: 0.5rem; font-size: 0.95rem; }

/* ---------- Messages ---------- */
[data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    box-shadow: none;
    padding: 0.9rem 0;
    gap: 0.9rem;
    animation: fadeIn 0.3s ease both;
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* User messages: right-aligned pill bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    flex-direction: row-reverse;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"],
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
    background: var(--surface);
    border-radius: 20px;
    padding: 0.7rem 1.1rem;
    max-width: 75%;
    width: fit-content;
}

/* Avatars */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] {
    background: var(--surface) !important;
    border-radius: 50% !important;
}
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="chatAvatarIcon-assistant"] { background: var(--accent) !important; }

[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li {
    font-size: 0.97rem; line-height: 1.7; color: var(--text);
}

/* ---------- Input bar ---------- */
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {
    background: linear-gradient(to top, var(--bg) 70%, transparent);
}
[data-testid="stChatInput"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 28px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.25);
    transition: border-color 0.2s ease;
}
[data-testid="stChatInput"]:focus-within { border-color: rgba(255, 255, 255, 0.3); }
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text) !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted); }
[data-testid="stChatInput"] button {
    background: var(--text); color: var(--bg); border-radius: 50%;
}
[data-testid="stChatInput"] button:disabled { background: #4a4a4a; color: #777; }

/* Spinner + scrollbar */
[data-testid="stSpinner"] { color: var(--muted); }
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: #3d3d3d; border-radius: 8px; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- Load models once (cached across reruns) ----------
@st.cache_resource(show_spinner=False)
def load_vector_store():
    embedding_model = create_embeddings()
    return Chroma(
        persist_directory="./resume_vectorDb",
        embedding_function=embedding_model,
    )


vector_store = load_vector_store()

# ---------- Session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None

SUGGESTIONS = [
    "Summarize this resume in 3 lines",
    "What are the key technical skills?",
    "List the projects and what they do",
    "What education and certifications are listed?",
]

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><div class="logo">✨</div>Resume AI</div>',
        unsafe_allow_html=True,
    )
    if st.button("＋  New chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending = None
        st.rerun()

    st.markdown('<div class="sb-label">Try asking</div>', unsafe_allow_html=True)
    for i, s in enumerate(SUGGESTIONS):
        if st.button(s, key=f"sb_{i}", use_container_width=True):
            st.session_state.pending = s
            st.rerun()

# ---------- Read input (typed or from a suggestion click) ----------
typed_query = st.chat_input("Message Resume AI…")
query = typed_query or st.session_state.pending
st.session_state.pending = None

# ---------- Welcome screen ----------
if not st.session_state.messages and not query:
    st.markdown(
        """
        <div class="hero">
            <h1>What would you like to know?</h1>
            <p>Ask anything about the resume — skills, projects, experience, education.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, s in enumerate(SUGGESTIONS):
        with cols[i % 2]:
            if st.button(s, key=f"card_{i}", use_container_width=True):
                st.session_state.pending = s
                st.rerun()

# ---------- Render chat history ----------
for msg in st.session_state.messages:
    avatar = "🧑‍💻" if msg["role"] == "user" else "✨"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ---------- Handle a new question ----------
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="✨"):
        with st.spinner("Thinking…"):
            # Search relevant chunks
            answer, _ = answer_question(query, vector_store)

            # Convert documents → context
            content = "\n\n".join(doc.page_content for doc in data)

            # Send context + question to LLM
            answer = str(ask_llm(content, query))

        # Streaming-style typewriter effect
        box = st.empty()
        typed = ""
        for word in answer.split(" "):
            typed += word + " "
            box.markdown(typed + "▌")
            time.sleep(0.02)
        box.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})