"""Clientes cloud con tool calling nativo (OpenAI + AWS Bedrock / Claude).

Backends usados por notebooks 02–03:
  - openai  → API OpenAI (o compatible vía OPENAI_BASE_URL)
  - aws / bedrock → Anthropic vía Bedrock Converse + toolConfig

El formato interno de mensajes es estilo OpenAI (role/content/tool_calls),
igual que consume `agent_graph.py`. Cada cliente traduce al wire format del proveedor.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv


def _normalize_openai_tool_call(tc: Any) -> dict[str, Any]:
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


def openai_tools_to_bedrock(tools: list[dict] | None) -> dict[str, Any] | None:
    """OpenAI `tools=[{type:function,...}]` → Bedrock `toolConfig`."""
    if not tools:
        return None
    specs = []
    for t in tools:
        fn = t.get("function", t)
        specs.append(
            {
                "toolSpec": {
                    "name": fn["name"],
                    "description": fn.get("description") or fn["name"],
                    "inputSchema": {"json": fn.get("parameters") or {"type": "object", "properties": {}}},
                }
            }
        )
    return {"tools": specs}


class CloudOpenAI:
    """Chat + tools vía API OpenAI (o base_url compatible)."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        from openai import OpenAI

        load_dotenv()
        self.provider = "openai"
        self.model = (
            model
            or os.environ.get("OPENAI_MODEL")
            or os.environ.get("OPENAI_MODEL_ID")
            or "gpt-4o-mini"
        )
        # Default del SDK es read=600s; si la 2ª llamada (post-tools) cuelga,
        # el notebook parece "trabado en step 1" durante ~10 minutos.
        timeout_s = float(os.environ.get("OPENAI_TIMEOUT_S", "60"))
        kwargs: dict[str, Any] = {
            "api_key": api_key or os.environ.get("OPENAI_API_KEY"),
            "timeout": timeout_s,
            "max_retries": int(os.environ.get("OPENAI_MAX_RETRIES", "1")),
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
            print("----- messages (openai) -----")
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
            out["tool_calls"] = [_normalize_openai_tool_call(tc) for tc in choice.tool_calls]
        return out


class CloudBedrock:
    """Chat + tools vía AWS Bedrock Converse (Claude / Anthropic en Bedrock)."""

    def __init__(
        self,
        model: str | None = None,
        region: str | None = None,
    ):
        import boto3
        from botocore.config import Config

        load_dotenv()
        self.provider = "bedrock"
        self.model = model or os.environ.get(
            "BEDROCK_MODEL_ID_CLAUDE",
            "global.anthropic.claude-sonnet-4-6",
        )
        self.region = region or os.environ.get("AWS_REGION", "us-east-1")
        timeout_s = float(os.environ.get("BEDROCK_TIMEOUT_S", "60"))
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=self.region,
            config=Config(
                connect_timeout=10,
                read_timeout=timeout_s,
                retries={"max_attempts": 2, "mode": "standard"},
            ),
        )

    def _split_system(self, messages: list[dict]) -> tuple[list[dict] | None, list[dict]]:
        system_chunks: list[dict] = []
        rest: list[dict] = []
        for msg in messages:
            if msg.get("role") == "system":
                system_chunks.append({"text": msg.get("content") or ""})
            else:
                rest.append(msg)
        return (system_chunks or None), rest

    def _messages_for_api(self, messages: list[dict]) -> list[dict]:
        """Traduce mensajes internos (estilo OpenAI) → Bedrock Converse."""
        out: list[dict] = []
        pending_tool_results: list[dict] = []

        def flush_tool_results() -> None:
            nonlocal pending_tool_results
            if pending_tool_results:
                out.append({"role": "user", "content": pending_tool_results})
                pending_tool_results = []

        for msg in messages:
            role = msg.get("role")
            if role == "user":
                flush_tool_results()
                out.append({"role": "user", "content": [{"text": msg.get("content") or ""}]})
            elif role == "assistant":
                flush_tool_results()
                content: list[dict] = []
                text = msg.get("content") or ""
                if text:
                    content.append({"text": text})
                for i, tc in enumerate(msg.get("tool_calls") or []):
                    tc_id = tc.get("id") or f"tooluse_{i}"
                    args = tc["function"]["arguments"]
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"_raw": args}
                    content.append(
                        {
                            "toolUse": {
                                "toolUseId": tc_id,
                                "name": tc["function"]["name"],
                                "input": args,
                            }
                        }
                    )
                if not content:
                    content = [{"text": ""}]
                out.append({"role": "assistant", "content": content})
            elif role == "tool":
                raw = msg.get("content", "")
                try:
                    payload = json.loads(raw) if isinstance(raw, str) else raw
                    result_content = [{"json": payload}]
                except (json.JSONDecodeError, TypeError):
                    result_content = [{"text": str(raw)}]
                pending_tool_results.append(
                    {
                        "toolResult": {
                            "toolUseId": msg.get("tool_call_id") or "tooluse_0",
                            "content": result_content,
                        }
                    }
                )
            else:
                flush_tool_results()
                out.append({"role": "user", "content": [{"text": str(msg.get("content") or "")}]})

        flush_tool_results()
        return out

    def _response_to_internal(self, response: dict[str, Any]) -> dict[str, Any]:
        message = response["output"]["message"]
        texts: list[str] = []
        tool_calls: list[dict] = []
        for block in message.get("content") or []:
            if "text" in block:
                texts.append(block["text"])
            if "toolUse" in block:
                tu = block["toolUse"]
                tool_calls.append(
                    {
                        "id": tu["toolUseId"],
                        "type": "function",
                        "function": {
                            "name": tu["name"],
                            "arguments": tu.get("input") or {},
                        },
                    }
                )
        out: dict[str, Any] = {
            "role": "assistant",
            "content": "\n".join(texts).strip(),
        }
        if tool_calls:
            out["tool_calls"] = tool_calls
        return out

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
        show_prompt: bool = False,
    ) -> dict[str, Any]:
        system, rest = self._split_system(messages)
        api_messages = self._messages_for_api(rest)
        tool_config = openai_tools_to_bedrock(tools)

        if show_prompt:
            print("----- messages (bedrock) -----")
            print(json.dumps(api_messages, indent=2, ensure_ascii=False))
            print("----- system -----")
            print(json.dumps(system, indent=2, ensure_ascii=False))
            print("----- toolConfig -----")
            print(json.dumps(tool_config, indent=2, ensure_ascii=False))
            print("----- fin -----")

        kwargs: dict[str, Any] = {
            "modelId": self.model,
            "messages": api_messages,
            "inferenceConfig": {"temperature": temperature},
        }
        if system:
            kwargs["system"] = system
        if tool_config:
            kwargs["toolConfig"] = tool_config

        resp = self.client.converse(**kwargs)
        return self._response_to_internal(resp)


def load_llm(backend: str, model: str | None = None):
    """Factory: backend in {local, openai, aws, bedrock}.

    `aws` y `bedrock` son alias del mismo cliente Bedrock/Claude.
    """
    b = backend.strip().lower()
    if b == "local":
        from common.llm_local import load_local_qwen

        return load_local_qwen(model_id=model) if model else load_local_qwen()
    if b == "openai":
        return CloudOpenAI(model=model)
    if b in {"aws", "bedrock"}:
        return CloudBedrock(model=model)
    raise ValueError(
        f"BACKEND debe ser 'local', 'openai' o 'aws'/'bedrock', got {backend!r}"
    )
