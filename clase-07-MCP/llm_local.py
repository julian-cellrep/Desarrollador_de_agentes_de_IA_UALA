"""Helpers de Qwen2.5 local para tool calling (notebooks 01–02).

Encapsula carga del modelo, apply_chat_template, generate y parseo de
<tool_call>…</tool_call> al formato de mensajes estilo Transformers/OpenAI.
"""

from __future__ import annotations

import json
import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def try_parse_tool_calls(content: str) -> dict[str, Any]:
    """Parsea <tool_call>...</tool_call> al formato de mensajes de Transformers.

    Adaptado del guide oficial de Qwen2.5 function calling.
    """
    tool_calls: list[dict[str, Any]] = []
    offset = 0
    pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    for i, m in enumerate(re.finditer(pattern, content, flags=re.DOTALL)):
        if i == 0:
            offset = m.start()
        try:
            func = json.loads(m.group(1))
            if isinstance(func.get("arguments"), str):
                func["arguments"] = json.loads(func["arguments"])
            tool_calls.append({"type": "function", "function": func})
        except json.JSONDecodeError as e:
            print(f"Failed to parse tool call JSON: {m.group(1)!r} ({e})")

    if tool_calls:
        preface = content[:offset].strip() if offset > 0 else ""
        return {"role": "assistant", "content": preface, "tool_calls": tool_calls}

    cleaned = re.sub(r"<\|im_end\|>\s*$", "", content).strip()
    return {"role": "assistant", "content": cleaned}


class LocalQwen:
    """Wrapper mínimo alrededor de Qwen2.5-Instruct + chat template con tools."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID):
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto",
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

    def render_prompt(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,
    ) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
        )

    def generate_from_messages(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_new_tokens: int = 512,
        show_prompt: bool = False,
    ) -> tuple[str, str]:
        """Aplica el chat template y genera texto nuevo.

        Returns:
            (prompt_text, generated_text)
        """
        prompt_text = self.render_prompt(messages, tools=tools, add_generation_prompt=True)
        if show_prompt:
            print("----- prompt enviado al modelo -----")
            print(prompt_text)
            print("----- fin prompt -----\n")

        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
        generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
        return prompt_text, generated_text

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_new_tokens: int = 512,
        show_prompt: bool = False,
    ) -> dict[str, Any]:
        """Una vuelta de generación → mensaje assistant (posiblemente con tool_calls)."""
        _, generated = self.generate_from_messages(
            messages,
            tools=tools,
            max_new_tokens=max_new_tokens,
            show_prompt=show_prompt,
        )
        return try_parse_tool_calls(generated)


def load_local_qwen(model_id: str = DEFAULT_MODEL_ID) -> LocalQwen:
    """Carga el modelo e imprime device/dtype (útil en notebooks)."""
    print("device CUDA:", torch.cuda.is_available())
    print(
        "device MPS :",
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(),
    )
    llm = LocalQwen(model_id=model_id)
    print("Modelo device:", llm.device)
    print("dtype        :", next(llm.model.parameters()).dtype)
    return llm
