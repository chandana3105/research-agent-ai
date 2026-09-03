# 🔬 AI Research Agent

Give it a topic. It searches the web, reads the sources, and writes you a full research report with citations.

**Live demo:** [your-app.streamlit.app](https://your-app.streamlit.app) <- replace with your URL

---

## How it works

```
You give a topic
      ↓
Agent plans search queries (ReAct loop)
      ↓
web_search  ->  Tavily API (real-time web results)
scrape_page ->  BeautifulSoup (full page content)
      ↓
Agent refines queries, digs deeper
      ↓
Structured report with citations and References
```

The agent uses LangGraph's ReAct loop. It reasons about what to search, reads the results, decides whether to dig deeper or try a different angle, and keeps going until it has enough to write a proper report.

---

## Features

- Choose your model: Claude Opus 4.8, GPT-4o, Gemini 1.5 Pro, or Llama 3.1 locally
- Real-time web search via Tavily
- Full page scraping via BeautifulSoup, not just snippets
- Streamlit web UI with live tool call feed and report download
- CLI mode for scripting
- Users bring their own API keys, nothing is stored server-side

---

## Supported Models

| Model | Provider | API Key |
|-------|----------|---------|
| Claude Opus 4.8 | Anthropic | [console.anthropic.com](https://console.anthropic.com) |
| GPT-4o | OpenAI | [platform.openai.com](https://platform.openai.com) |
| Gemini 1.5 Pro | Google | [aistudio.google.com](https://aistudio.google.com) (free tier) |
| Llama 3.1 | Ollama (local) | No key needed |

All models also need a Tavily API key for web search. Free tier gives 1,000 searches per month at [tavily.com](https://tavily.com).

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up your keys
```bash
cp .env.example .env
# Add your API keys to .env
```

### 3. Run the web UI
```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Enter your keys in the sidebar and start researching.

### 4. Or use the CLI
```bash
python agent.py "Impact of AI on healthcare in 2024"
python agent.py "Latest breakthroughs in quantum computing"
python agent.py "Climate change policies in the EU 2025" --model "GPT-4o (OpenAI)"
```

Saves the report as a `.md` file in your current directory.

---

## What the report looks like

Every report includes:
- An executive summary (3 to 5 sentences)
- Organized sections covering all key aspects of the topic
- In-text citations like `[Source 1]`
- A numbered References section with all source URLs

---

## Project Structure

| File | Purpose |
|------|---------|
| `agent.py` | LangGraph agent, tools, multi-model support |
| `app.py` | Streamlit web UI |
| `requirements.txt` | Python dependencies |
| `.env.example` | API key template |
| `.streamlit/config.toml` | UI theme |

## Tools the Agent Uses

| Tool | What it does |
|------|-------------|
| `web_search` | Searches via Tavily, returns titles, URLs and snippets |
| `scrape_page` | Fetches a URL and extracts the full page text |
| `search_and_scrape` | Searches and scrapes the top 3 results in one call |

---

## Stack

Python, LangChain, LangGraph, Anthropic Claude, OpenAI, Google Gemini, Ollama, Tavily, BeautifulSoup4, Streamlit
