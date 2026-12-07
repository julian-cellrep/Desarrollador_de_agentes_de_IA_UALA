"""Helpers de Qwen2.5 local para tool calling (notebooks 01–02).

Encapsula carga del modelo, apply_chat_template, generate y parseo de
<tool_call>…</tool_call> al formato de mensajes estilo Transformers/OpenAI.

Nota de performance (MPS/CPU): mantené `max_new_tokens` acotado; en Apple Silicon
un 7B generando cientos de tokens por paso puede tardar varios minutos.
El stop es solo `<|im_end|>` para permitir varios `<tool_call>` en paralelo.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
# Suficiente para un tool call JSON o una respuesta corta; evitá 512 en demos locales.
DEFAULT_MAX_NEW_TOKENS = 1024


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
        self.provider = "local"
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto",
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

        # IDs de fin de turno (Qwen chat)
        eos_ids = []
        if self.tokenizer.eos_token_id is not None:
            eos_ids.append(self.tokenizer.eos_token_id)
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
            eos_ids.append(im_end)
        self._eos_token_id = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)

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
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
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
        n_prompt = int(inputs["input_ids"].shape[1])
        print(
            f"[local] generate: prompt_tokens={n_prompt} max_new_tokens={max_new_tokens} device={self.device}",
            flush=True,
        )

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if self._eos_token_id is not None:
            gen_kwargs["eos_token_id"] = self._eos_token_id

        # Solo <|im_end|>: si también paramos en </tool_call>, el modelo no puede
        # emitir varios tool calls en paralelo en la misma generación.
        # Requiere transformers reciente; si no está, seguimos igual.
        try:
            gen_kwargs["stop_strings"] = ["<|im_end|>"]
            gen_kwargs["tokenizer"] = self.tokenizer
        except Exception:
            pass

        t0 = time.perf_counter()
        with torch.no_grad():
            try:
                output_ids = self.model.generate(**inputs, **gen_kwargs)
            except TypeError:
                # transformers viejo sin stop_strings
                gen_kwargs.pop("stop_strings", None)
                gen_kwargs.pop("tokenizer", None)
                output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0, n_prompt:]
        generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
        print(
            f"[local] generate done in {time.perf_counter() - t0:.1f}s "
            f"(new_tokens={int(new_tokens.shape[0])})",
            flush=True,
        )
        return prompt_text, generated_text

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        show_prompt: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Una vuelta de generación → mensaje assistant (posiblemente con tool_calls)."""
        # Ignoramos kwargs cloud-only (temperature, etc.)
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
    print(f"max_new_tokens default: {DEFAULT_MAX_NEW_TOKENS}")
    return llm
