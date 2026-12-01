# AI Research Agent

Give it a topic and it searches the web, reads the most useful pages in full, and writes a report with citations and a reference list. It is built on LangGraph and you can run it on Claude, GPT-4o, Gemini, or Llama running locally through Ollama.

## How it works

The agent runs a ReAct loop in LangGraph. It decides what to search for, reads the results, and then either digs deeper into a promising source or tries a different query. When it has enough material it writes the report.

It has three tools:

| Tool | What it does |
|------|-------------|
| `web_search` | Searches the web with the Tavily API and returns titles, URLs and snippets |
| `scrape_page` | Downloads a page and pulls out the main text with BeautifulSoup |
| `search_and_scrape` | Searches and then scrapes the top three results in one call |

Every report has a short executive summary, sections covering the main parts of the topic, in-text citations like [Source 1], and a numbered list of every URL used.

### Checkpointing

Research runs can take a few minutes and make dozens of calls, so a network error or rate limit halfway through used to mean starting again. Now every step of the graph is saved to a SQLite file under a thread id. If a run stops, you can pick it up from the last saved step instead of repeating the searches.

### Slack alerts

If you set a Slack incoming webhook, the agent posts a message when a report is done, with the topic, the model, the thread id, the word count and a short preview. If there is no webhook it just skips this, and a failed alert never breaks the run.

## Models

| Model | Provider | Needs an API key |
|-------|----------|-----------------|
| Claude Opus 4.8 | Anthropic | Yes, from console.anthropic.com |
| GPT-4o | OpenAI | Yes, from platform.openai.com |
| Gemini 1.5 Pro | Google | Yes, free tier at aistudio.google.com |
| Llama 3.1 | Ollama, runs locally | No |

Every model also needs a Tavily key for search. The free tier gives you 1,000 searches a month at tavily.com.

## Running it

Install the dependencies and add your keys:

```bash
pip install -r requirements.txt
cp .env.example .env
```

Start the web app, which opens at http://localhost:8501. You paste your keys into the sidebar and they are only kept for that session.

```bash
streamlit run app.py
```

Or use the command line, which saves the report as a Markdown file:

```bash
python agent.py "Impact of AI on healthcare in 2024"
python agent.py "Climate change policies in the EU 2025" --model "GPT-4o (OpenAI)"
```

Each run prints its thread id. To resume one that was interrupted:

```bash
python agent.py "Generative AI regulation" --thread regs01
python agent.py "Generative AI regulation" --thread regs01 --resume
```

For Slack alerts, create an incoming webhook (https://api.slack.com/messaging/webhooks) and put it in `.env` as `SLACK_WEBHOOK_URL`, or paste it into the sidebar of the web app.

## Tests

```bash
pytest
```

The tests run offline. They swap in a scripted fake model and a fake search, then check that runs are saved step by step, that a run which fails halfway resumes from where it stopped without redoing the search, and that the Slack alert is sent once and never crashes the run.

## Files

| File | Purpose |
|------|---------|
| `agent.py` | The LangGraph agent, tools, model setup, checkpointing and Slack alerts |
| `app.py` | Streamlit web app |
| `tests/` | pytest suite |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for API keys and settings |

## Built with

Python, LangChain, LangGraph with a SQLite checkpointer, Tavily, BeautifulSoup, Streamlit, Slack webhooks, and the Anthropic, OpenAI, Google and Ollama model APIs.
