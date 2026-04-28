#conda activate ai_ten
# streamlit run app.py
# http://localhost:8502/
import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re


# Load Models
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    llm_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    return embed_model, tokenizer, llm_model


# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv(r'H:\DEPI\RAG\Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv')
    df = df[['instruction', 'response']].dropna().drop_duplicates()
    return df


# Build Index
@st.cache_resource
def build_index(df, _model):
    embeddings = _model.encode(df['instruction'].tolist())
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index


# Retrieve
def retrieve(query, model, index, df, k=5):
    query_vec = model.encode([query]).astype("float32")
    D, I = index.search(query_vec, k)
    results = df.iloc[I[0]].copy()
    results["distance"] = D[0]
    return results


def clean_response_text(text):
    text = str(text)
    text = text.replace("\n", " ")
    text = re.sub(r"\{\{.*?\}\}", "", text)
    text = re.sub(r"''|\"\"", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_marketing_filler(text):
    """Remove common marketing and filler phrases from response."""
    filler_patterns = [
        r"your\s+patience\s+and\s+cooperation\s+are\s+truly\s+appreciated",
        r"we\s+understand\s+your\s+curiosity",
        r"may\s+i\s+kindly\s+ask\s+you",
        r"with\s+this\s+information",
        r"we\s+can\s+guide\s+you",
        r"thank\s+you\s+for\s+your\s+patience",
        r"is\s+truly\s+appreciated",
        r"we\s+appreciate",
        r"we\s+value",
        r"to\s+provide\s+you\s+with",
        r"for\s+your\s+understanding",
        r"please\s+note\s+that",
        r"kindly\s+note",
    ]
    
    text = text.lower()
    for pattern in filler_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_intent(query):
    q = query.lower().strip()

    name_patterns = [
        r"\bwhat\s+is\s+your\s+name\b",
        r"\byour\s+name\b",
        r"\bاسمك\b",
        r"\bname\b",
    ]
    if any(re.search(p, q) for p in name_patterns):
        return "bot_name"
    
    refund_patterns = [r"refund", r"money\s+back", r"return\s+money"]
    if any(re.search(p, q) for p in refund_patterns):
        return "refund"
    
    shipping_patterns = [r"shipment|shipping|delivery|track|where|location"]
    if any(re.search(p, q) for p in shipping_patterns):
        return "shipping"

    return "support"

# RAG Pipeline
def rag_pipeline(query, embed_model, index, df, tokenizer, llm_model):
    intent = detect_intent(query)
    if intent == "bot_name":
        return "My name is S3 Customer Support Assistant."

    retrieved = retrieve(query, embed_model, index, df, k=5)
    best_distance = float(retrieved["distance"].iloc[0])

    top_contexts = [clean_response_text(t) for t in retrieved["response"].head(2).tolist()]
    contexts = "\n".join([c for c in top_contexts if c])

    if intent == "refund":
        return "Refunds typically take 5-10 business days after approval. Please provide your order number for details."
    
    if intent == "shipping":
        return "To track your shipment, please share your order number and we'll provide tracking information."
    
    if best_distance > 1.8:
        return "I can help with that. Please provide more details or your order number so I can assist you better."

    prompt = f"""
You are a brief, direct e-commerce support assistant.
Rules:
1) Answer in the same language as the user question.
2) Use only the context provided.
3) Keep the answer SHORT: max 2 sentences.
4) Do not use placeholders, marketing phrases, or dramatic tone.
5) Be direct and fact-based. No fluff.

Context:
{contexts[:1500]}

Question:
{query}

Answer:
"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

    outputs = llm_model.generate(
        **inputs,
        max_new_tokens=70,
        do_sample=False,
        repetition_penalty=1.3,
        no_repeat_ngram_size=3,
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    answer = clean_response_text(answer)
    answer = remove_marketing_filler(answer)

    if len(answer) < 20 or query.lower() in answer.lower():
        fallback_answer = clean_response_text(retrieved['response'].iloc[0])
        fallback_answer = remove_marketing_filler(fallback_answer)
        if query.lower() in fallback_answer.lower() or len(fallback_answer) < 20:
            answer = "I'm here to help. Please provide your order number or more details about your issue."
        else:
            answer = fallback_answer

    # Final guard: truncate if still too long
    answer = re.sub(r"\s+", " ", answer).strip()
    
    if len(answer) > 300:
        sentences = answer.split(". ")
        answer = ". ".join(sentences[:2])
        if not answer.endswith("."):
            answer += "."

    return answer


def inject_ui_styles():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Space+Grotesk:wght@500;700&display=swap');

:root {
    --bg-1: #f6f8ff;
    --bg-2: #e9fbf6;
    --ink: #10242b;
    --muted: #44606b;
    --brand: #0ea5a4;
    --brand-2: #f59e0b;
    --card: rgba(255, 255, 255, 0.8);
    --border: rgba(16, 36, 43, 0.12);
}

.stApp {
    font-family: 'Cairo', sans-serif;
    color: var(--ink);
    background:
      radial-gradient(circle at 12% 10%, rgba(14, 165, 164, 0.15), transparent 30%),
      radial-gradient(circle at 88% 85%, rgba(245, 158, 11, 0.15), transparent 28%),
      linear-gradient(145deg, var(--bg-1), var(--bg-2));
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f2a32 0%, #163943 100%);
}

[data-testid="stSidebar"] * {
    color: #eaf7f5;
}

[data-testid="stSidebar"] .stButton > button {
    background: transparent;
    color: #d8ece8;
    border: 1px solid rgba(216, 236, 232, 0.35);
    border-radius: 10px;
    font-size: 0.88rem;
    padding: 0.35rem 0.6rem;
    transition: all 180ms ease;
}

[data-testid="stSidebar"] .stButton > button:hover {
    color: #ffffff;
    border-color: rgba(216, 236, 232, 0.7);
    background: rgba(216, 236, 232, 0.08);
}

.hero-wrap {
    border: 1px solid var(--border);
    border-radius: 22px;
    padding: 1.15rem 1.25rem;
    background: linear-gradient(120deg, rgba(255,255,255,0.88), rgba(255,255,255,0.66));
    backdrop-filter: blur(6px);
    box-shadow: 0 18px 40px rgba(16, 36, 43, 0.08);
    animation: cardIn 700ms ease-out;
}

.hero-kicker {
    display: inline-block;
    padding: 0.28rem 0.68rem;
    border-radius: 999px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.4px;
    color: #0b3c45;
    background: linear-gradient(90deg, rgba(14,165,164,0.23), rgba(245,158,11,0.22));
}

.hero-title {
    margin-top: 0.65rem;
    margin-bottom: 0.2rem;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    letter-spacing: 0.2px;
    font-size: clamp(1.3rem, 2vw, 2rem);
    color: #0f2a32;
}

.hero-sub {
    margin: 0;
    color: var(--muted);
    font-size: 0.96rem;
}

[data-testid="stChatMessage"] {
    border-radius: 16px;
    border: 1px solid var(--border);
    box-shadow: 0 6px 16px rgba(16, 36, 43, 0.06);
    background: rgba(255, 255, 255, 0.74);
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    line-height: 1.68;
    font-size: 0.98rem;
}

div[data-testid="stChatMessageContent"] {
    animation: fadeUp 260ms ease-out;
}

[data-testid="stChatInput"] {
    border-radius: 14px;
}

.quick-actions-title {
    margin: 0.8rem 0 0.35rem;
    font-size: 0.9rem;
    color: var(--muted);
}

.empty-state {
    border: 1px dashed rgba(16, 36, 43, 0.25);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    color: #38525b;
    background: rgba(255, 255, 255, 0.45);
}

@keyframes fadeUp {
    from {
        transform: translateY(8px);
        opacity: 0;
    }
    to {
        transform: translateY(0);
        opacity: 1;
    }
}

@keyframes cardIn {
    from {
        transform: translateY(10px);
        opacity: 0;
    }
    to {
        transform: translateY(0);
        opacity: 1;
    }
}

@media (max-width: 768px) {
    .hero-wrap {
        padding: 0.95rem;
        border-radius: 16px;
    }

    .hero-sub {
        font-size: 0.9rem;
    }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_hero():
    st.markdown(
        """
        <div class="hero-wrap">
            <span class="hero-kicker">S3 SUPPORT AI</span>
            <h1 class="hero-title">Customer Support Chatbot</h1>
            <p class="hero-sub">Fast, clear replies for order issues, payments, and shipping questions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# UI
st.set_page_config(page_title="S3 Chatbot", page_icon="🤖", layout="wide")
inject_ui_styles()
render_hero()

embed_model, tokenizer, llm_model = load_models()
df = load_data()
index = build_index(df, embed_model)

with st.sidebar:
    st.markdown("### Control Panel")
    st.caption("S3 Assistant is optimized for short, practical support answers.")
    st.metric("Knowledge Rows", f"{len(df):,}")
    st.metric("Model", "flan-t5-small")
    if st.button("Reset chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown("<p class='quick-actions-title'>Quick prompts</p>", unsafe_allow_html=True)
quick_cols = st.columns(3)
selected_prompt = None

if quick_cols[0].button("Cancel my order", use_container_width=True):
    selected_prompt = "I want to cancel my order"
if quick_cols[1].button("Where is my shipment?", use_container_width=True):
    selected_prompt = "Where is my shipment now?"
if quick_cols[2].button("Refund status", use_container_width=True):
    selected_prompt = "When will I get my refund?"

if not st.session_state.messages:
    st.markdown(
        "<div class='empty-state'>Start with a quick prompt above or ask your own question below.</div>",
        unsafe_allow_html=True,
    )

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

typed_prompt = st.chat_input("Ask anything about your order, delivery, or refund...")
prompt = typed_prompt if typed_prompt else selected_prompt

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = rag_pipeline(prompt, embed_model, index, df, tokenizer, llm_model)
            st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
