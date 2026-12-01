# 🔬 AI Research Agent

An autonomous research agent that takes any topic, searches the web in real time, scrapes full-page content, and writes a structured, cited report. Powered by LangGraph and your choice of LLM.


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

The agent uses **LangGraph's ReAct loop**. It reasons about what to search, reads results, decides to dig deeper or pivot queries, and repeats until it has enough to write a thorough report.

---

## Features

- **Multi-model support**: Claude Opus 4.8, GPT-4o, Gemini 1.5 Pro, or Llama 3.1 (local)
- **Real-time web search** via Tavily API
- **Full-page scraping** via BeautifulSoup, not just snippets
- **Streamlit web UI** with live tool-call feed and report download
- **CLI mode** for scripting and automation
- **Persistent checkpointing**: every step of the LangGraph run is saved to SQLite under a thread id, so an interrupted run can be resumed where it stopped
- **Slack alerts**: posts a summary to a Slack incoming webhook when a research task completes
- **User-supplied API keys**: nothing is stored server-side

---

## Supported Models

| Model | Provider | API Key Required |
|-------|----------|-----------------|
| Claude Opus 4.8 | Anthropic | Yes: [console.anthropic.com](https://console.anthropic.com) |
| GPT-4o | OpenAI | Yes: [platform.openai.com](https://platform.openai.com) |
| Gemini 1.5 Pro | Google | Yes (free tier): [aistudio.google.com](https://aistudio.google.com) |
| Llama 3.1 | Ollama (local) | No: [ollama.com](https://ollama.com) |

All models also require a **Tavily API key** for web search (free tier: 1,000 searches/month: [tavily.com](https://tavily.com)).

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

### 5. Checkpointing and resuming
Each run prints its thread id. State is saved to `checkpoints.sqlite` after every graph step, so if a run is interrupted (network error, rate limit, Ctrl+C) you can continue it instead of starting over:
```bash
python agent.py "Generative AI regulation" --thread regs01
# ...interrupted...
python agent.py "Generative AI regulation" --thread regs01 --resume
```

### 6. Slack alerts
Create a Slack [incoming webhook](https://api.slack.com/messaging/webhooks) and set `SLACK_WEBHOOK_URL` in `.env` (or paste it in the web UI sidebar). When a task finishes, the agent posts the topic, model, thread id, word count and a preview of the report. Without a webhook, alerts are skipped; a failed alert never fails the run.

### 7. Tests
```bash
pytest
```

---

## Output Format

Every report includes:
- **Executive Summary** (3to5 sentences)
- **Organized sections** covering all key aspects
- **In-text citations** like `[Source 1]`
- **References** section with all source URLs

---

## Project Structure

| File | Purpose |
|------|---------|
| `agent.py` | LangGraph agent, tools, multi-model support |
| `app.py` | Streamlit web UI |
| `tests/` | pytest suite: checkpoint persistence and resume, Slack alerts |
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

Python · LangChain · LangGraph (SQLite checkpointer) · Slack webhooks · Anthropic Claude · OpenAI · Google Gemini · Ollama · Tavily · BeautifulSoup4 · Streamlit
