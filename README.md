# AI Research Agent

An agentic research tool powered by **LangChain + Claude** that searches the web, scrapes content, and writes a structured, sourced report on any topic.

## How it works

```
You give a topic
      ↓
Claude decides what to search
      ↓
web_search  →  Tavily API (real-time web results)
scrape_page →  BeautifulSoup (full page content)
      ↓
Claude synthesizes findings
      ↓
Structured report with citations + References section
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get API keys
- **Anthropic** — https://console.anthropic.com
- **Tavily** (free tier: 1000 searches/month) — https://tavily.com

### 3. Configure environment
```bash
cp .env.example .env
# Edit .env and add your keys
```

`.env`:
```
ANTHROPIC_API_KEY=sk-ant-...
TAVILY_API_KEY=tvly-...
```

## Usage

```bash
python agent.py "Impact of AI on healthcare in 2024"
python agent.py "Latest breakthroughs in quantum computing"
python agent.py "Climate change policies in the EU 2025"
```

The agent will:
1. Run multiple searches to gather sources
2. Scrape and read key pages in full
3. Synthesize a structured report with citations
4. Save the report as a `.md` file in the current directory

## Output format

Every report includes:
- **Executive Summary**
- **Organized sections** by topic aspects
- **In-text citations** like `[Source 1]`
- **References** section with all URLs

## Architecture

| File | Purpose |
|------|---------|
| `agent.py` | Agent definition, tools, and runner |
| `requirements.txt` | Python dependencies |
| `.env` | Your API keys (never commit this) |

## Tools the agent can use

| Tool | What it does |
|------|-------------|
| `web_search` | Searches web via Tavily, returns snippets + URLs |
| `scrape_page` | Fetches a URL and extracts full page text |
| `search_and_scrape` | Combines both — searches then scrapes top 3 results |
