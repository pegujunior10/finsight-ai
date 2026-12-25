"""FinSight agent: a tool-calling loop on the Gemini API (google-genai SDK).

The loop is written out by hand, not hidden inside automatic function calling,
because the capstone evaluates each tool call (which tool, which arguments, how long it took).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from google import genai
from google.genai import types

from finsight.agent.prompts import SYSTEM_PROMPT
from finsight.config import load_config
from finsight.tools.registry import run_tool, tool_definitions

BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens, which are billed as output
    cache_read_tokens: int = 0
    latency_s: float = 0.0
    stop_reason: str = ""
    cost_usd: float = 0.0
    messages: list = field(default_factory=list)  # full conversation, for follow-up questions


class FinSightAgent:
    def __init__(self, cfg: dict | None = None, retrieval_mode: str | None = None,
                 tools_enabled: bool | None = None, client: genai.Client | None = None):
        self.cfg = cfg or load_config()
        self.mode = retrieval_mode or self.cfg["retrieval"]["mode"]
        enabled = self.cfg["tools"]["enabled"] if tools_enabled is None else tools_enabled
        self.tools = tool_definitions(self.mode, enabled)
        # Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment / .env.
        self.client = client or genai.Client()
        declarations = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                                  parameters_json_schema=t["parameters"]) for t in self.tools]
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            # We run the tools ourselves so every call can be logged and scored.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=self.cfg["llm"]["max_tokens"],
        )

    def ask(self, question: str, history: list | None = None) -> AgentResult:
        llm = self.cfg["llm"]
        contents = list(history or []) + [types.Content(role="user", parts=[types.Part(text=question)])]
        res = AgentResult(answer="")
        start = time.perf_counter()
        last_content = None

        for _ in range(llm["max_steps"]):
            response = self.client.models.generate_content(model=llm["model"], contents=contents, config=self.config)
            u = response.usage_metadata
            if u:
                res.input_tokens += u.prompt_token_count or 0
                res.output_tokens += (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
                res.cache_read_tokens += u.cached_content_token_count or 0

            candidate = response.candidates[0] if response.candidates else None
            if candidate is None:  # the prompt itself was blocked
                res.stop_reason = "PROMPT_BLOCKED"
                break
            res.stop_reason = candidate.finish_reason.name if candidate.finish_reason else ""
            if candidate.content:
                # Append the model's turn unchanged: it carries thought signatures the API needs back.
                contents.append(candidate.content)
                last_content = candidate.content

            calls = response.function_calls or []
            if calls:
                parts = []
                for fc in calls:
                    t0 = time.perf_counter()
                    output, is_error = run_tool(fc.name, dict(fc.args or {}), self.mode)
                    parsed = json.loads(output)
                    res.tool_calls.append({"name": fc.name, "input": dict(fc.args or {}), "is_error": is_error,
                                           "seconds": round(time.perf_counter() - t0, 3), "output": parsed})
                    parts.append(types.Part.from_function_response(
                        name=fc.name, id=fc.id, response={"error": parsed} if is_error else {"result": parsed}))
                # All results of one turn go back together.
                contents.append(types.Content(role="user", parts=parts))
                continue
            break
        else:
            res.stop_reason = "max_steps"

        text = ""
        if last_content and last_content.parts and res.stop_reason != "max_steps":
            text = "".join(p.text for p in last_content.parts if p.text and not p.thought).strip()
        if res.stop_reason in BLOCKED or res.stop_reason == "PROMPT_BLOCKED":
            text = text or "I can't help with that request."
        elif res.stop_reason == "MAX_TOKENS":
            text += "\n\n[Answer cut off: raise llm.max_tokens in the config.]"
        elif res.stop_reason == "max_steps":
            text = "I could not finish within the tool-call limit. Try a narrower question."
        res.answer = text
        res.latency_s = round(time.perf_counter() - start, 2)
        price = llm["price_per_mtok"]
        res.cost_usd = round((res.input_tokens * price["input"] + res.output_tokens * price["output"]) / 1e6, 5)
        res.messages = contents
        return res


if __name__ == "__main__":
    import sys

    from google.genai import errors

    q = " ".join(sys.argv[1:]) or "What was TCS's revenue in FY24?"
    try:
        r = FinSightAgent().ask(q)
    except ValueError as e:  # raised when no API key is found
        raise SystemExit(f"{e}\nPut GEMINI_API_KEY=... in .env (key from aistudio.google.com).")
    except errors.ClientError as e:
        hint = " (quota: wait a minute, or pick another model in configs/config.yaml)" if e.code == 429 else ""
        raise SystemExit(f"Gemini API error {e.code} {e.status}: {e.message}{hint}")
    except errors.ServerError as e:
        raise SystemExit(f"Gemini server error {e.code}: {e.message}. Try again shortly.")
    print(r.answer)
    print(f"\n{len(r.tool_calls)} tool calls, {r.latency_s}s, {r.input_tokens:,} in / {r.output_tokens:,} out tokens")
