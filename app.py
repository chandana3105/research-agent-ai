"""
Streamlit UI for the AI Research Agent.
Users provide their own API keys — nothing is stored server-side.
Run with: streamlit run app.py
"""

import os
import queue
import threading
from datetime import datetime

import streamlit as st

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #666; font-size: 1rem; margin-bottom: 1.5rem; }
    .tool-call {
        background: #f0f4ff;
        border-left: 3px solid #667eea;
        padding: 0.4rem 0.8rem;
        border-radius: 0 6px 6px 0;
        font-family: monospace;
        font-size: 0.85rem;
        margin: 0.2rem 0;
        color: #333;
    }
    .model-badge {
        display: inline-block;
        background: #667eea22;
        color: #667eea;
        border: 1px solid #667eea55;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .key-note {
        background: #fffbeb;
        border: 1px solid #fcd34d;
        border-radius: 8px;
        padding: 0.6rem 0.9rem;
        font-size: 0.82rem;
        color: #92400e;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

import uuid  # noqa: E402

from agent import MODELS, build_agent, completion_message, make_checkpointer, notify_slack, stream_agent  # noqa: E402


@st.cache_resource
def get_checkpointer():
    """One SQLite checkpointer shared by every run of this app process."""
    return make_checkpointer()

# ── Session state ─────────────────────────────────────────────────────────────

for key, default in [("report", None), ("topic", ""), ("used_model", ""), ("history", [])]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Header ────────────────────────────────────────────────────────────────────

st.markdown('<div class="main-header">🔬 AI Research Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Searches the web · Scrapes sources · Writes cited reports</div>', unsafe_allow_html=True)

# ── Sidebar: API keys + model selector ───────────────────────────────────────

with st.sidebar:
    st.markdown("### 🔑 Your API Keys")
    st.markdown('<div class="key-note">🔒 Keys are used only for your session and never stored.</div>', unsafe_allow_html=True)

    tavily_key = st.text_input(
        "Tavily API Key (required for web search)",
        type="password",
        placeholder="tvly-...",
        help="Free at tavily.com — 1,000 searches/month",
    )

    st.markdown("---")
    st.markdown("**Choose a model and paste its key:**")

    anthropic_key = st.text_input(
        "Anthropic API Key → Claude Opus 4.8",
        type="password",
        placeholder="sk-ant-...",
        help="console.anthropic.com",
    )
    openai_key = st.text_input(
        "OpenAI API Key → GPT-4o",
        type="password",
        placeholder="sk-...",
        help="platform.openai.com",
    )
    google_key = st.text_input(
        "Google API Key → Gemini 1.5 Pro",
        type="password",
        placeholder="AIza...",
        help="aistudio.google.com — free tier available",
    )

    st.markdown("**Ollama (local, no key needed)**")
    use_ollama = st.checkbox("Use Llama 3.1 via Ollama", value=False, help="Requires Ollama installed locally")

    # Build list of available models based on what the user entered
    avail = []
    if anthropic_key:
        avail.append("Claude Opus 4.8 (Anthropic)")
    if openai_key:
        avail.append("GPT-4o (OpenAI)")
    if google_key:
        avail.append("Gemini 1.5 Pro (Google)")
    if use_ollama:
        avail.append("Llama 3.1 (Ollama — Local)")

    st.markdown("---")

    if not tavily_key:
        st.warning("⚠ Tavily key required for web search.")
    if not avail:
        st.warning("⚠ Enter at least one model API key above.")

    if avail:
        selected_model = st.selectbox("Active model", options=avail, index=0)
    else:
        selected_model = None

    st.markdown("---")
    slack_webhook = st.text_input(
        "Slack webhook URL (optional)",
        type="password",
        placeholder="https://hooks.slack.com/services/...",
        help="Posts a message to Slack when a report is finished",
    )

    st.markdown("---")
    st.markdown("**Get free API keys:**")
    st.markdown("""
- [Tavily](https://tavily.com) — 1,000 free searches/mo
- [Anthropic](https://console.anthropic.com)
- [OpenAI](https://platform.openai.com)
- [Google AI Studio](https://aistudio.google.com) — free tier
- [Ollama](https://ollama.com) — fully local, free
    """)

    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📄 Past Reports")
        for i, (t, r, m) in enumerate(st.session_state.history):
            label = f"📄 {t[:35]}{'…' if len(t) > 35 else ''}"
            if st.button(label, key=f"hist_{i}", use_container_width=True):
                st.session_state.report = r
                st.session_state.topic = t
                st.session_state.used_model = m
                st.rerun()

# ── Main: topic input ─────────────────────────────────────────────────────────

col1, col2 = st.columns([4, 1])
with col1:
    topic = st.text_input(
        "Research topic",
        placeholder='e.g. "Impact of AI on healthcare in 2024"',
        label_visibility="collapsed",
    )
with col2:
    run_btn = st.button("Research", type="primary", use_container_width=True, disabled=(not avail or not tavily_key))

with st.expander("Need ideas? Try one of these"):
    examples = [
        "Latest breakthroughs in quantum computing 2024",
        "Climate change policies in the EU 2025",
        "Rise of autonomous vehicles — current state and challenges",
        "Generative AI regulation worldwide",
        "Impact of GLP-1 drugs like Ozempic on obesity treatment",
    ]
    cols = st.columns(2)
    for i, ex in enumerate(examples):
        if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
            topic = ex
            run_btn = True

# ── Run agent ─────────────────────────────────────────────────────────────────

def run_agent_streaming(
    topic: str,
    model_name: str,
    user_env: dict,
    log_q: queue.Queue,
    result_q: queue.Queue,
    checkpointer,
    thread_id: str,
    slack_webhook: str,
):
    # Inject user-supplied keys into this thread's environment
    original = {}
    for k, v in user_env.items():
        original[k] = os.environ.get(k)
        os.environ[k] = v

    try:
        ag = build_agent(model_name, checkpointer=checkpointer)
        inputs = {"messages": [{"role": "user", "content": f"Research this topic thoroughly and write a sourced report: {topic}"}]}
        config = {"configurable": {"thread_id": thread_id}}

        def log_tool(tc):
            preview = str(list(tc["args"].values())[0])[:80] if tc["args"] else ""
            log_q.put(("tool", tc["name"], preview))

        final_message = stream_agent(ag, inputs, config, on_tool_call=log_tool)
        notify_slack(completion_message(topic, model_name, thread_id, final_message), webhook_url=slack_webhook or None)
        result_q.put(("ok", final_message))
    except Exception as e:
        result_q.put(("err", str(e)))
    finally:
        # Restore original env
        for k, v in original.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if run_btn and topic and selected_model and tavily_key:
    st.session_state.report = None
    st.session_state.topic = topic
    st.session_state.used_model = selected_model

    # Build env dict from user-supplied keys
    user_env = {"TAVILY_API_KEY": tavily_key}
    if anthropic_key:
        user_env["ANTHROPIC_API_KEY"] = anthropic_key
    if openai_key:
        user_env["OPENAI_API_KEY"] = openai_key
    if google_key:
        user_env["GOOGLE_API_KEY"] = google_key

    st.markdown("---")
    st.markdown(f"### Researching: *{topic}*")
    st.markdown(f'<div class="model-badge">🤖 {selected_model}</div>', unsafe_allow_html=True)

    log_placeholder = st.empty()
    progress_bar = st.progress(0, text="Starting research…")

    log_lines: list[str] = []
    log_q: queue.Queue = queue.Queue()
    result_q: queue.Queue = queue.Queue()

    thread = threading.Thread(
        target=run_agent_streaming,
        args=(topic, selected_model, user_env, log_q, result_q, get_checkpointer(), uuid.uuid4().hex[:12], slack_webhook),
        daemon=True,
    )
    thread.start()

    step_count = 0
    while thread.is_alive() or not log_q.empty():
        try:
            kind, name, preview = log_q.get(timeout=0.3)
            emoji = {"web_search": "🔍", "scrape_page": "📄", "search_and_scrape": "🔎"}.get(name, "⚙️")
            log_lines.append(f'<div class="tool-call">{emoji} <b>{name}</b>({preview}…)</div>')
            log_placeholder.markdown("\n".join(log_lines), unsafe_allow_html=True)
            step_count += 1
            progress_bar.progress(min(step_count * 8, 90), text=f"Running: {name}…")
        except queue.Empty:
            pass

    thread.join()
    progress_bar.progress(100, text="Writing report…")
    status, payload = result_q.get()

    if status == "err":
        st.error(f"Agent error: {payload}")
    else:
        report = payload if isinstance(payload, str) else str(payload)
        st.session_state.report = report
        st.session_state.history.insert(0, (topic, report, selected_model))
        progress_bar.empty()
        st.success(f"Report ready! Generated with **{selected_model}**")

elif run_btn and not topic:
    st.warning("Please enter a research topic.")

# ── Display report ────────────────────────────────────────────────────────────

if st.session_state.report:
    st.markdown("---")

    if st.session_state.used_model:
        st.markdown(f'<div class="model-badge">🤖 {st.session_state.used_model}</div>', unsafe_allow_html=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() or c in " _-" else "_" for c in st.session_state.topic)[:40]

    st.download_button(
        label="⬇ Download .md",
        data=(
            f"# Research Report: {st.session_state.topic}\n\n"
            f"*Model: {st.session_state.used_model} · "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n"
            f"{st.session_state.report}"
        ),
        file_name=f"report_{safe_name}_{timestamp}.md",
        mime="text/markdown",
    )

    st.markdown(st.session_state.report)
