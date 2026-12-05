"""Cliente cloud con tool calling nativo (OpenAI-compatible).

Usado por el notebook 02 cuando BACKEND=\"cloud\". Requiere OPENAI_API_KEY
(o compatible) en el entorno / .env de la raíz del repo.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


def _normalize_tool_call(tc: Any) -> dict[str, Any]:
    """OpenAI SDK object → dict con arguments ya parseados a dict."""
    fn = tc.function
    args = fn.arguments
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"_raw": args}
    return {
        "id": getattr(tc, "id", None),
        "type": "function",
        "function": {"name": fn.name, "arguments": args},
    }


class CloudOpenAI:
    """Chat + tools vía API OpenAI (o base_url compatible)."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        load_dotenv()
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        kwargs: dict[str, Any] = {
            "api_key": api_key or os.environ.get("OPENAI_API_KEY"),
        }
        base = base_url or os.environ.get("OPENAI_BASE_URL")
        if base:
            kwargs["base_url"] = base
        self.client = OpenAI(**kwargs)

    def _messages_for_api(self, messages: list[dict]) -> list[dict]:
        """Ajusta tool messages al formato OpenAI (tool_call_id)."""
        out: list[dict] = []
        pending_ids: list[str] = []
        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                api_tcs = []
                pending_ids = []
                for i, tc in enumerate(msg["tool_calls"]):
                    tc_id = tc.get("id") or f"call_{i}"
                    pending_ids.append(tc_id)
                    args = tc["function"]["arguments"]
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    api_tcs.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": args,
                            },
                        }
                    )
                out.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or None,
                        "tool_calls": api_tcs,
                    }
                )
            elif role == "tool":
                tc_id = msg.get("tool_call_id")
                if not tc_id and pending_ids:
                    tc_id = pending_ids.pop(0)
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id or "call_0",
                        "content": msg.get("content", ""),
                    }
                )
            else:
                out.append({"role": role, "content": msg.get("content", "")})
        return out

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
        show_prompt: bool = False,
    ) -> dict[str, Any]:
        api_messages = self._messages_for_api(messages)
        if show_prompt:
            print("----- messages (cloud) -----")
            print(json.dumps(api_messages, indent=2, ensure_ascii=False))
            print("----- tools -----")
            print(json.dumps(tools or [], indent=2, ensure_ascii=False))
            print("----- fin -----")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        out: dict[str, Any] = {
            "role": "assistant",
            "content": choice.content or "",
        }
        if choice.tool_calls:
            out["tool_calls"] = [_normalize_tool_call(tc) for tc in choice.tool_calls]
        return out
