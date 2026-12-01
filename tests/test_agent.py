"""Tests for checkpointing, resume and Slack alerts.

The LLM and the web search are replaced with fakes, so these run offline
and without API keys.
"""

from typing import Any

import pytest
import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import agent


class ScriptedChatModel(BaseChatModel):
    """Returns a fixed sequence of replies; can fail once to simulate a crash."""

    replies: list
    fail_on_call: int | None = None
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise ConnectionError("simulated outage")
        reply = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        return ChatResult(generations=[ChatGeneration(message=reply)])


def search_then_answer():
    return [
        AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "solid state batteries"}, "id": "call_1"}]),
        AIMessage(content="## Executive summary\nSolid state batteries are promising [Source 1].\n\n## References\n1. https://example.com"),
    ]


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "_tavily_search", lambda q, max_results=5: [
        {"title": "Battery news", "url": "https://example.com", "content": "Solid state batteries are improving."}
    ])
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    return agent.make_checkpointer(str(tmp_path / "ckpt.sqlite"))


def test_run_is_checkpointed(monkeypatch, offline):
    llm = ScriptedChatModel(replies=search_then_answer())
    monkeypatch.setattr(agent, "build_llm", lambda name: llm)

    report = agent.research("solid state batteries", model_name="x", save_to_file=False,
                            thread_id="t1", checkpointer=offline)

    assert "Executive summary" in report
    state = offline.get({"configurable": {"thread_id": "t1"}})
    messages = state["channel_values"]["messages"]
    # human question, AI tool call, tool result, final AI answer
    assert [m.type for m in messages] == ["human", "ai", "tool", "ai"]


def test_interrupted_run_resumes_from_checkpoint(monkeypatch, offline):
    # Second LLM call (after the search tool ran) fails, like a dropped connection.
    llm = ScriptedChatModel(replies=search_then_answer(), fail_on_call=2)
    monkeypatch.setattr(agent, "build_llm", lambda name: llm)

    with pytest.raises(ConnectionError):
        agent.research("solid state batteries", model_name="x", save_to_file=False,
                       thread_id="t2", checkpointer=offline)

    saved = offline.get({"configurable": {"thread_id": "t2"}})["channel_values"]["messages"]
    assert saved[-1].type == "tool"  # the search result survived the crash

    report = agent.research("solid state batteries", model_name="x", save_to_file=False,
                            thread_id="t2", resume=True, checkpointer=offline)

    assert "Executive summary" in report
    assert llm.calls == 3  # resumed at the failed step; the search was not re-run from scratch


def test_slack_alert_sent_on_completion(monkeypatch, offline):
    llm = ScriptedChatModel(replies=search_then_answer())
    monkeypatch.setattr(agent, "build_llm", lambda name: llm)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.test/abc")
    sent = []

    class Ok:
        def raise_for_status(self):
            pass

    real_post = requests.post

    def fake_post(url, *args, **kwargs):
        if url.startswith("https://hooks.slack.test"):
            sent.append(kwargs["json"]["text"])
            return Ok()
        return real_post(url, *args, **kwargs)

    monkeypatch.setattr(agent.requests, "post", fake_post)

    agent.research("solid state batteries", model_name="x", save_to_file=False,
                   thread_id="t3", checkpointer=offline)

    assert len(sent) == 1
    assert "Research complete" in sent[0] and "solid state batteries" in sent[0] and "t3" in sent[0]


def test_slack_skipped_without_webhook(monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    assert agent.notify_slack("hi") is False


def test_slack_failure_does_not_raise(monkeypatch):
    def boom(*args, **kwargs):
        raise requests.ConnectionError("slack down")

    monkeypatch.setattr(agent.requests, "post", boom)
    assert agent.notify_slack("hi", webhook_url="https://hooks.slack.test/x") is False
