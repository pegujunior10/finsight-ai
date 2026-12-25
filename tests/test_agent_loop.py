"""Tests the agent's tool-calling loop with a fake Gemini client: no API key, no quota used."""
import pytest

pytest.importorskip("google.genai")

from google.genai import types  # noqa: E402

from finsight.agent.agent import FinSightAgent  # noqa: E402

CFG = {
    "llm": {"model": "gemini-test", "max_tokens": 16000, "max_steps": 4,
            "price_per_mtok": {"input": 1.0, "output": 2.0}},
    "retrieval": {"mode": "none"},
    "tools": {"enabled": True},
}


def response(parts, finish="STOP", prompt=100, out=10, thoughts=5):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=out, thoughts_token_count=thoughts))


def call(name, args, cid):
    return types.Part(function_call=types.FunctionCall(name=name, args=args, id=cid))


class FakeModels:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def generate_content(self, **kwargs):
        self.calls.append({**kwargs, "contents": list(kwargs["contents"])})
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def test_tool_call_then_answer():
    client = FakeClient([
        response([call("calculate", {"expression": "(25000 - 22000) / 22000 * 100"}, "c1")]),
        response([types.Part(text="thinking...", thought=True),
                  types.Part(text="Revenue grew 13.64% [TCS FY24 p.10].")], prompt=200, out=20),
    ])
    r = FinSightAgent(cfg=CFG, client=client).ask("How much did revenue grow?")

    assert r.answer == "Revenue grew 13.64% [TCS FY24 p.10]."   # thought parts are not shown
    assert r.tool_calls[0]["name"] == "calculate"
    assert r.tool_calls[0]["output"]["result"] == pytest.approx(13.636364)
    assert (r.input_tokens, r.output_tokens) == (300, 40)       # output includes thinking tokens
    assert r.cost_usd == pytest.approx((300 * 1 + 40 * 2) / 1e6, abs=1e-5)

    # Second request: user question, model's function call, our function response (same id).
    sent = client.models.calls[1]["contents"]
    assert [c.role for c in sent] == ["user", "model", "user"]
    fr = sent[2].parts[0].function_response
    assert fr.name == "calculate" and fr.id == "c1" and "result" in fr.response

    cfg = client.models.calls[0]["config"]
    assert cfg.automatic_function_calling.disable is True
    assert {d.name for d in cfg.tools[0].function_declarations} == {
        "get_financials", "calculate", "get_stock_price", "get_risk_score"}


def test_blocked_and_step_limit():
    client = FakeClient([response([], finish="SAFETY")])
    assert FinSightAgent(cfg=CFG, client=client).ask("x").answer == "I can't help with that request."

    loop = [response([call("calculate", {"expression": "1+1"}, f"c{i}")]) for i in range(4)]
    r = FinSightAgent(cfg=CFG, client=FakeClient(loop)).ask("x")
    assert r.stop_reason == "max_steps" and "tool-call limit" in r.answer


def test_tool_errors_are_sent_back_as_errors():
    client = FakeClient([response([call("calculate", {"expression": "import os"}, "c1")]),
                         response([types.Part(text="Could not compute that.")])])
    r = FinSightAgent(cfg=CFG, client=client).ask("x")
    assert r.tool_calls[0]["is_error"] is True
    assert "error" in client.models.calls[1]["contents"][2].parts[0].function_response.response
