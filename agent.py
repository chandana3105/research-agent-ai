"""
Research Agent — uses LangChain + LangGraph to search the web,
scrape content, and write a sourced report.
Supports: Claude (Anthropic), GPT-4o (OpenAI), Gemini (Google), Llama (Ollama)
"""

import os
import sys
from datetime import datetime

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent

load_dotenv()

# ── Model registry ────────────────────────────────────────────────────────────

MODELS = {
    "Claude Opus 4.8 (Anthropic)": {
        "provider": "anthropic",
        "model_id": "claude-opus-4-8",
        "env_key": "ANTHROPIC_API_KEY",
        "description": "Best quality · Recommended",
    },
    "GPT-4o (OpenAI)": {
        "provider": "openai",
        "model_id": "gpt-4o",
        "env_key": "OPENAI_API_KEY",
        "description": "Great quality · Widely used",
    },
    "Gemini 1.5 Pro (Google)": {
        "provider": "google",
        "model_id": "gemini-1.5-pro",
        "env_key": "GOOGLE_API_KEY",
        "description": "Free tier available",
    },
    "Llama 3.1 (Ollama — Local)": {
        "provider": "ollama",
        "model_id": "llama3.1",
        "env_key": None,
        "description": "Free · Runs locally · No API key needed",
    },
}


def build_llm(model_name: str):
    """Instantiate and return an LLM for the given model name."""
    cfg = MODELS[model_name]
    provider = cfg["provider"]

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=cfg["model_id"],
            anthropic_api_key=os.environ["ANTHROPIC_API_KEY"],
            max_tokens=8192,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=cfg["model_id"],
            api_key=os.environ["OPENAI_API_KEY"],
        )

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=cfg["model_id"],
            google_api_key=os.environ["GOOGLE_API_KEY"],
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=cfg["model_id"])

    raise ValueError(f"Unknown provider: {provider}")


def available_models() -> list[str]:
    """Return model names whose API key is present (Ollama always included)."""
    result = []
    for name, cfg in MODELS.items():
        if cfg["env_key"] is None or os.environ.get(cfg["env_key"]):
            result.append(name)
    return result


# ── Helper functions ──────────────────────────────────────────────────────────

def _tavily_search(query: str, max_results: int = 5) -> list[dict]:
    api_key = os.environ.get("TAVILY_API_KEY", "")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY not set in .env")
    resp = requests.post(
        "https://api.tavily.com/search",
        json={"api_key": api_key, "query": query, "max_results": max_results},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


def _scrape_url(url: str, max_chars: int = 4000) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0 (ResearchBot/1.0)"}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:max_chars]
    except Exception as exc:
        return f"[Could not scrape {url}: {exc}]"


# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def web_search(query: str) -> str:
    """Search the web for current information on a topic.

    Args:
        query: The search query string.

    Returns:
        A numbered list of results with title, URL, and snippet.
    """
    results = _tavily_search(query)
    if not results:
        return "No results found."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. [{r.get('title', 'No title')}]({r.get('url', '')})")
        lines.append(f"   {r.get('content', '')[:300]}")
    return "\n".join(lines)


@tool
def scrape_page(url: str) -> str:
    """Scrape and return the main text content of a web page.

    Args:
        url: The full URL of the page to scrape.

    Returns:
        Extracted plain text from the page (up to ~4000 chars).
    """
    return _scrape_url(url)


@tool
def search_and_scrape(query: str) -> str:
    """Search the web and scrape the top 3 results for richer content.

    Use this when snippets aren't enough and you need full page details.

    Args:
        query: The search query string.

    Returns:
        Combined content from top 3 pages with source URLs.
    """
    results = _tavily_search(query, max_results=3)
    if not results:
        return "No results found."
    combined = []
    for r in results:
        url = r.get("url", "")
        title = r.get("title", "No title")
        text = _scrape_url(url)
        combined.append(f"## Source: {title}\nURL: {url}\n\n{text}\n")
    return "\n---\n".join(combined)


TOOLS = [web_search, scrape_page, search_and_scrape]

SYSTEM_PROMPT = """\
You are an expert research assistant. When given a topic:

1. Use web_search to find relevant, recent sources.
2. Use scrape_page or search_and_scrape to read the full content of the most
   promising pages.
3. Repeat searches with refined queries to cover all key aspects of the topic.
4. Synthesize your findings into a well-structured, sourced report.

Your final report MUST include:
- An executive summary (3-5 sentences)
- Clearly organized sections covering the main aspects of the topic
- In-text citations using [Source N] notation
- A numbered "References" section at the end listing every URL you used

Be factual, balanced, and cite your sources for every claim.\
"""


def build_agent(model_name: str):
    """Build and return a LangGraph agent for the given model name."""
    llm = build_llm(model_name)
    return create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT)


# ── Runner ────────────────────────────────────────────────────────────────────

def research(topic: str, model_name: str | None = None, save_to_file: bool = True) -> str:
    """Run the research agent on a topic and return the report."""
    if model_name is None:
        model_name = next(iter(available_models()))

    print(f"\n{'='*60}")
    print(f"  RESEARCH AGENT  |  {model_name}")
    print(f"  Topic: {topic}")
    print(f"{'='*60}\n")

    agent = build_agent(model_name)
    messages = [{"role": "user", "content": f"Research this topic thoroughly and write a sourced report: {topic}"}]

    final_message = ""
    for step in agent.stream({"messages": messages}, stream_mode="values"):
        last = step["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            for tc in last.tool_calls:
                print(f"🔍 {tc['name']}({list(tc['args'].values())[0] if tc['args'] else ''})")
        elif hasattr(last, "content") and last.content and last.type == "ai":
            final_message = last.content

    report = final_message if isinstance(final_message, str) else str(final_message)

    if save_to_file:
        safe_name = "".join(c if c.isalnum() or c in " _-" else "_" for c in topic)[:50]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{safe_name}_{timestamp}.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"# Research Report: {topic}\n\n")
            f.write(f"*Model: {model_name} · Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n")
            f.write(report)
        print(f"\n✅ Report saved to: {filename}")

    return report


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("Usage:  python agent.py <topic> [--model <model name>]")
        print('Example: python agent.py "AI in healthcare" --model "GPT-4o (OpenAI)"')
        sys.exit(1)

    model_arg = None
    if "--model" in args:
        idx = args.index("--model")
        model_arg = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    topic = " ".join(args)
    model_arg = model_arg or next(iter(available_models()))

    report = research(topic, model_name=model_arg)
    print("\n" + "=" * 60 + "\nFINAL REPORT\n" + "=" * 60)
    print(report)
