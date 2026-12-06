# app.py
import streamlit as st
from openai import OpenAI, APIStatusError
import anthropic
import time

# ==========================================
# 1. PAGE CONFIG
# ==========================================
# app.py - ADD THESE LINES RIGHT AFTER set_page_config

st.set_page_config(
    page_title="🤖 Multi-AI Dashboard", layout="wide", initial_sidebar_state="collapsed"
)

# 1. Force Mobile Viewport (prevents zoom on input focus)
st.markdown(
    """
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
""",
    unsafe_allow_html=True,
)

# 2. Hide "Made with Streamlit" footer & Hamburger menu (cleaner look)
st.markdown(
    """
<style>
/* Hide default footer & menu */
#MainMenu {visibility: hidden;} footer {visibility: hidden;}

/* Reduce top/bottom padding for more chat space */
.block-container {padding-top: 2rem; padding-bottom: 2rem;}

/* Make chat input stick to bottom on mobile */
[data-testid="stChatInput"] {position: sticky; bottom: 0; background: white; z-index: 99; padding-top: 10px;}
/* Dark mode support for input bar */
@media (prefers-color-scheme: dark) { [data-testid="stChatInput"] { background: #0E1117; } }
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 2. LOAD KEYS
# ==========================================
OPENAI_KEY = st.secrets.get("OPENAI_API_KEY")
ANTHROPIC_KEY = st.secrets.get("ANTHROPIC_API_KEY")
NVIDIA_KEY = st.secrets.get("NVIDIA_API_KEY")

openai_client = OpenAI(api_key=OPENAI_KEY) if OPENAI_KEY else None
anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_KEY) if ANTHROPIC_KEY else None
nvidia_client = (
    OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=NVIDIA_KEY)
    if NVIDIA_KEY
    else None
)


# ==========================================
# 3. DYNAMIC MODEL FETCHING (Cached 1 Hour)
# ==========================================
@st.cache_data(ttl=3600, show_spinner="Fetching live NVIDIA models...")
def fetch_nvidia_models(
    _client,
):  # _client prefix tells streamlit not to hash the client object
    if not _client:
        return []
    try:
        response = _client.models.list()
        # Filter for chat/completion models usually (id contains 'instruct' or 'chat' or 'nemotron')
        # NVIDIA returns many embedding/rerank models too. We filter them out.
        chat_models = [
            m.id
            for m in response.data
            if any(
                kw in m.id.lower()
                for kw in [
                    "instruct",
                    "chat",
                    "nemotron",
                    "llama",
                    "mistral",
                    "mixtral",
                    "qwen",
                    "gemma",
                    "starcoder",
                    "codellama",
                    "deepseek",
                ]
            )
        ]
        return sorted(list(set(chat_models)))  # Unique + Sorted
    except Exception as e:
        st.warning(f"⚠️ Could not fetch live NVIDIA models: {e}. Using fallback list.")
        return []


# Categorize models for pretty sidebar grouping
def categorize_models(model_ids):
    cats = {}
    for mid in model_ids:
        low = mid.lower()
        if "nemotron" in low:
            cat = "🤖 Nemotron"
        elif "llama" in low:
            cat = "🦙 Llama"
        elif "mistral" in low or "mixtral" in low:
            cat = "🌊 Mistral/Mixtral"
        elif "qwen" in low:
            cat = "🐉 Qwen"
        elif "gemma" in low:
            cat = "💎 Gemma"
        elif "deepseek" in low:
            cat = "🔍 DeepSeek"
        elif "code" in low or "starcoder" in low:
            cat = "💻 Code Models"
        else:
            cat = "📦 Other"
        cats.setdefault(cat, []).append(mid)
    return cats


# ==========================================
# 4. BUILD MODEL REGISTRY
# ==========================================
MODELS = {}

# Static Providers (OpenAI, Anthropic)
if openai_client:
    MODELS["🟢 OpenAI"] = {
        "gpt-4o": {"client": "openai", "model_id": "gpt-4o"},
        "gpt-4o-mini": {"client": "openai", "model_id": "gpt-4o-mini"},
        "o1-preview": {"client": "openai", "model_id": "o1-preview"},
    }

if anthropic_client:
    MODELS["🟣 Anthropic"] = {
        "claude-3-5-sonnet": {
            "client": "anthropic",
            "model_id": "claude-3-5-sonnet-20241022",
        },
        "claude-3-haiku": {
            "client": "anthropic",
            "model_id": "claude-3-haiku-20240307",
        },
    }

# Dynamic NVIDIA
if nvidia_client:
    live_ids = fetch_nvidia_models(nvidia_client)
    if live_ids:
        categorized = categorize_models(live_ids)
        for cat_name, ids in categorized.items():
            MODELS[f"🟠 NVIDIA - {cat_name}"] = {
                mid.split("/")[-1]: {"client": "nvidia", "model_id": mid} for mid in ids
            }
    else:
        # Fallback if API fetch failed completely
        MODELS["🟠 NVIDIA (Fallback)"] = {
            "nemotron-4-340b": {
                "client": "nvidia",
                "model_id": "nvidia/nemotron-4-340b-instruct",
            },
        }

# Flatten for selectbox
MODEL_OPTIONS = {
    f"{cat} > {name}": info
    for cat, models in MODELS.items()
    for name, info in models.items()
}

# ==========================================
# 5. ERROR HANDLING
# ==========================================
if not MODEL_OPTIONS:
    st.error("🚨 **No API Keys Found!**")
    st.markdown("Add keys to `.streamlit/secrets.toml` and restart.")
    st.stop()

# ==========================================
# 6. SESSION STATE
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_model_key" not in st.session_state:
    st.session_state.current_model_key = list(MODEL_OPTIONS.keys())[0]

# ==========================================
# 7. SIDEBAR
# ==========================================
with st.sidebar:
    st.header("⚙️ Control Panel")

    selected_key = st.selectbox(
        "Select Model",
        options=list(MODEL_OPTIONS.keys()),
        index=list(MODEL_OPTIONS.keys()).index(st.session_state.current_model_key),
    )

    if selected_key != st.session_state.current_model_key:
        st.session_state.messages = []
        st.session_state.current_model_key = selected_key
        st.rerun()

    model_info = MODEL_OPTIONS[selected_key]
    st.caption(
        f"Provider: **{model_info['client'].upper()}** | Model: `{model_info['model_id']}`"
    )

    temp = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Max Tokens", 256, 8192, 2048, 128)

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Refresh Model List", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.caption("**Active Providers:**")
    if openai_client:
        st.caption("✅ OpenAI")
    if anthropic_client:
        st.caption("✅ Anthropic")
    if nvidia_client:
        st.caption("✅ NVIDIA")

# ==========================================
# 8. MAIN CHAT
# ==========================================
st.title("🤖 Multi-AI Dashboard")
st.caption(f"Chatting with: **{selected_key}**")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full = ""
        try:
            c_type = model_info["client"]
            m_id = model_info["model_id"]
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]

            if c_type == "openai":
                stream = openai_client.chat.completions.create(
                    model=m_id,
                    messages=history,
                    temperature=temp,
                    max_tokens=max_tokens,
                    stream=True,
                )
                for ch in stream:
                    c = ch.choices[0].delta.content or ""
                    full += c
                    placeholder.markdown(full + "▌")

            elif c_type == "anthropic":
                with anthropic_client.messages.stream(
                    model=m_id,
                    max_tokens=max_tokens,
                    temperature=temp,
                    messages=history,
                ) as stream:
                    for text in stream.text_stream:
                        full += text
                        placeholder.markdown(full + "▌")

            elif c_type == "nvidia":
                stream = nvidia_client.chat.completions.create(
                    model=m_id,
                    messages=history,
                    temperature=temp,
                    max_tokens=max_tokens,
                    stream=True,
                )
                for ch in stream:
                    c = ch.choices[0].delta.content or ""
                    full += c
                    placeholder.markdown(full + "▌")

            placeholder.markdown(full)

        except APIStatusError as e:
            if e.status_code == 404 or e.status_code == 410:
                full = f"❌ **Model Unavailable ({e.status_code})**\n\n`{m_id}` has been retired/removed by NVIDIA.\n\n**Fix:** Click **'🔄 Refresh Model List'** in sidebar to load current models."
            else:
                full = f"❌ **API Error {e.status_code}:** {e.response.text if e.response else e}"
            placeholder.error(full)
        except Exception as e:
            full = f"❌ **Error:** {e}"
            placeholder.error(full)

    st.session_state.messages.append({"role": "assistant", "content": full})
