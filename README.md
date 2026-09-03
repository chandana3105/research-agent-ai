# 🔬 AI Research Agent

An autonomous research agent that takes any topic, searches the web in real time, scrapes full-page content, and writes a structured, cited report — powered by LangGraph and your choice of LLM.

**Live demo:** [your-app.streamlit.app](https://your-app.streamlit.app) ← replace with your URL

---

## How it works

```
You give a topic
      ↓
Agent plans search queries (ReAct loop)
      ↓
web_search  →  Tavily API (real-time web results)
scrape_page →  BeautifulSoup (full page content)
      ↓
Agent refines queries, digs deeper
      ↓
Structured report with citations + References
```

The agent uses **LangGraph's ReAct loop** — it reasons about what to search, reads results, decides to dig deeper or pivot queries, and repeats until it has enough to write a thorough report.

---

## Features

- **Multi-model support** — Claude Opus 4.8, GPT-4o, Gemini 1.5 Pro, or Llama 3.1 (local)
- **Real-time web search** via Tavily API
- **Full-page scraping** via BeautifulSoup — not just snippets
- **Streamlit web UI** with live tool-call feed and report download
- **CLI mode** for scripting and automation
- **User-supplied API keys** — no keys stored server-side

---

## Supported Models

| Model | Provider | API Key Required |
|-------|----------|-----------------|
| Claude Opus 4.8 | Anthropic | Yes — [console.anthropic.com](https://console.anthropic.com) |
| GPT-4o | OpenAI | Yes — [platform.openai.com](https://platform.openai.com) |
| Gemini 1.5 Pro | Google | Yes (free tier) — [aistudio.google.com](https://aistudio.google.com) |
| Llama 3.1 | Ollama (local) | No — [ollama.com](https://ollama.com) |

All models also require a **Tavily API key** for web search (free tier: 1,000 searches/month — [tavily.com](https://tavily.com)).

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up environment
```bash
cp .env.example .env
# Add your API keys to .env
```

### 3. Run the web UI
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`. Enter your API keys in the sidebar and start researching.

### 4. Or use the CLI
```bash
python agent.py "Impact of AI on healthcare in 2024"
python agent.py "Latest breakthroughs in quantum computing"
python agent.py "Climate change policies in the EU 2025" --model "GPT-4o (OpenAI)"
```
Saves the report as a `.md` file in the current directory.

---

## Output Format

Every report includes:
- **Executive Summary** (3–5 sentences)
- **Organized sections** covering all key aspects
- **In-text citations** like `[Source 1]`
- **References** section with all source URLs

---

## Project Structure

| File | Purpose |
|------|---------|
| `agent.py` | LangGraph agent, tools, multi-model support |
| `app.py` | Streamlit web UI |
| `requirements.txt` | Python dependencies |
| `.env.example` | API key template |
| `.streamlit/config.toml` | UI theme config |

## Tools the Agent Uses

| Tool | What it does |
|------|-------------|
| `web_search` | Searches web via Tavily, returns snippets + URLs |
| `scrape_page` | Fetches a URL and extracts full page text |
| `search_and_scrape` | Searches then scrapes top 3 results in one call |

---

## Stack

Python · LangChain · LangGraph · Anthropic Claude · OpenAI · Google Gemini · Ollama · Tavily · BeautifulSoup4 · Streamlit
