"""FinSight agent: a tool-calling loop on the Claude Messages API.

The loop is written out by hand, not hidden inside a framework, because the
capstone evaluates each tool call (which tool, which arguments, how long it took).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import anthropic

from finsight.agent.prompts import SYSTEM_PROMPT
from finsight.config import load_config
from finsight.tools.registry import run_tool, tool_definitions

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_s: float = 0.0
    stop_reason: str = ""
    cost_usd: float = 0.0
    messages: list = field(default_factory=list)  # full conversation, for follow-up questions


class FinSightAgent:
    def __init__(self, cfg: dict | None = None, retrieval_mode: str | None = None,
                 tools_enabled: bool | None = None, client: anthropic.Anthropic | None = None):
        self.cfg = cfg or load_config()
        self.mode = retrieval_mode or self.cfg["retrieval"]["mode"]
        enabled = self.cfg["tools"]["enabled"] if tools_enabled is None else tools_enabled
        self.tools = tool_definitions(self.mode, enabled)
        # Reads ANTHROPIC_API_KEY, or the profile from `ant auth login`.
        self.client = client or anthropic.Anthropic()

    def ask(self, question: str, history: list | None = None) -> AgentResult:
        llm = self.cfg["llm"]
        messages = list(history or []) + [{"role": "user", "content": question}]
        res = AgentResult(answer="")
        start = time.perf_counter()

        for _ in range(llm["max_steps"]):
            kwargs = dict(
                model=llm["model"],
                max_tokens=llm["max_tokens"],
                # The system prompt and tool list never change, so they are cached.
                system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
                messages=messages,
                thinking={"type": "adaptive"},
                output_config={"effort": llm["effort"]},
                # If a safety classifier declines, the API retries on a suitable fallback model.
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
            if self.tools:
                kwargs["tools"] = self.tools
            response = self.client.beta.messages.create(**kwargs)

            u = response.usage
            res.input_tokens += u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
            res.cache_read_tokens += u.cache_read_input_tokens or 0
            res.output_tokens += u.output_tokens
            res.stop_reason = response.stop_reason
            # Append the whole content (thinking blocks included) unchanged.
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    t0 = time.perf_counter()
                    output, is_error = run_tool(block.name, block.input, self.mode)
                    res.tool_calls.append({"name": block.name, "input": block.input, "is_error": is_error,
                                           "seconds": round(time.perf_counter() - t0, 3),
                                           "output": json.loads(output)})
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": output, "is_error": is_error})
                # All results of one turn go back in a single user message.
                messages.append({"role": "user", "content": results})
                continue
            if response.stop_reason == "pause_turn":
                continue
            break
        else:
            res.stop_reason = "max_steps"

        last = messages[-1]["content"] if messages[-1]["role"] == "assistant" else []
        text = "".join(b.text for b in last if getattr(b, "type", "") == "text").strip()
        if res.stop_reason == "refusal":
            text = text or "I can't help with that request."
        elif res.stop_reason == "max_tokens":
            text += "\n\n[Answer cut off: raise llm.max_tokens in the config.]"
        elif res.stop_reason == "max_steps":
            text = text or "I could not finish within the tool-call limit. Try a narrower question."
        res.answer = text
        res.latency_s = round(time.perf_counter() - start, 2)
        price = llm["price_per_mtok"]
        # Approximate: cached reads are billed lower than this, so this slightly overstates cost.
        res.cost_usd = round((res.input_tokens * price["input"] + res.output_tokens * price["output"]) / 1e6, 5)
        res.messages = messages
        return res


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What was TCS's revenue in FY24?"
    try:
        r = FinSightAgent().ask(q)
    except anthropic.AuthenticationError:
        raise SystemExit("Not signed in: run `ant auth login` or set ANTHROPIC_API_KEY in .env")
    except anthropic.RateLimitError:
        raise SystemExit("Rate limited after retries. Try again in a minute.")
    except anthropic.APIStatusError as e:
        raise SystemExit(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise SystemExit("Network error: check your internet connection.")
    print(r.answer)
    print(f"\n{len(r.tool_calls)} tool calls, {r.latency_s}s, ~${r.cost_usd}")
