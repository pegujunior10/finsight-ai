"""Tests the agent's tool-calling loop with a fake client: no API key, no cost."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("anthropic")

from finsight.agent.agent import FinSightAgent  # noqa: E402

CFG = {
    "llm": {"model": "claude-opus-5-5", "effort": "medium", "max_tokens": 16000, "max_steps": 4,
            "price_per_mtok": {"input": 4.0, "output": 20.0}},
    "retrieval": {"mode": "none"},
    "tools": {"enabled": True},
}


def usage(i, o):
    return NS(input_tokens=i, output_tokens=o, cache_creation_input_tokens=0, cache_read_input_tokens=0)


class FakeMessages:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def fake_client(responses):
    msgs = FakeMessages(responses)
    return NS(beta=NS(messages=msgs)), msgs


def test_tool_call_then_answer():
    tool_turn = NS(stop_reason="tool_use", usage=usage(1000, 50), content=[
        NS(type="tool_use", id="tu_1", name="calculate", input={"expression": "(25000 - 22000) / 22000 * 100"})])
    final = NS(stop_reason="end_turn", usage=usage(1200, 40), content=[
        NS(type="text", text="Revenue grew 13.64% [TCS FY24 p.10].")])
    client, msgs = fake_client([tool_turn, final])

    r = FinSightAgent(cfg=CFG, client=client).ask("How much did revenue grow?")

    assert r.answer == "Revenue grew 13.64% [TCS FY24 p.10]."
    assert r.tool_calls[0]["name"] == "calculate"
    assert r.tool_calls[0]["output"]["result"] == pytest.approx(13.636364)
    assert (r.input_tokens, r.output_tokens) == (2200, 90)
    assert r.cost_usd == pytest.approx((2200 * 4 + 90 * 20) / 1e6, abs=1e-5)
    # The tool result went back in one user message, matched by id.
    tool_msgs = [m for m in r.messages if m["role"] == "user" and isinstance(m["content"], list)]
    assert len(tool_msgs) == 1 and tool_msgs[0]["content"][0]["tool_use_id"] == "tu_1"
    assert [m["role"] for m in r.messages] == ["user", "assistant", "user", "assistant"]
    # Request settings: fallbacks on, adaptive thinking, no forced tool choice.
    first = msgs.calls[0]
    assert first["fallbacks"] == "default" and first["thinking"] == {"type": "adaptive"}
    assert "tool_choice" not in first
    assert {t["name"] for t in first["tools"]} == {"get_financials", "calculate", "get_stock_price", "get_risk_score"}


def test_refusal_and_step_limit():
    refusal = NS(stop_reason="refusal", usage=usage(10, 0), content=[])
    client, _ = fake_client([refusal])
    assert FinSightAgent(cfg=CFG, client=client).ask("x").answer == "I can't help with that request."

    loop = [NS(stop_reason="tool_use", usage=usage(10, 5), content=[
        NS(type="tool_use", id=f"t{i}", name="calculate", input={"expression": "1+1"})]) for i in range(4)]
    client, _ = fake_client(loop)
    r = FinSightAgent(cfg=CFG, client=client).ask("x")
    assert r.stop_reason == "max_steps" and "tool-call limit" in r.answer
