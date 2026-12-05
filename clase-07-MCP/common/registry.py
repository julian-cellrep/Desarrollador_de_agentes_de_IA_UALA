"""Registry de tools con contratos Pydantic, allowlist y timeouts (notebook 03)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Any, Callable, Type

from pydantic import BaseModel, Field, ValidationError


class ConvertCurrencyArgs(BaseModel):
    amount: float = Field(..., ge=0, description="Amount of money to convert (e.g. 100).")
    from_currency: str = Field(
        ...,
        min_length=3,
        max_length=3,
        description="ISO 4217 source currency code, e.g. USD, EUR, BRL.",
    )
    to_currency: str = Field(
        ...,
        min_length=3,
        max_length=3,
        description="ISO 4217 target currency code, e.g. USD, EUR, BRL.",
    )


class GetCurrentTemperatureArgs(BaseModel):
    location: str = Field(..., min_length=1, description="City or place name to geocode.")
    unit: str = Field(
        default="celsius",
        description='Temperature unit. Defaults to "celsius".',
    )


class GetTemperatureDateArgs(BaseModel):
    location: str = Field(..., min_length=1, description="City or place name to geocode.")
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description='Date as "YYYY-MM-DD".')
    unit: str = Field(
        default="celsius",
        description='Temperature unit. Defaults to "celsius".',
    )


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: Type[BaseModel]
    fn: Callable[..., Any]
    tags: tuple[str, ...] = ()
    timeout_s: float = 20.0


@dataclass
class ToolRegistry:
    """Catálogo descubrible: schemas para el LLM + ejecución validada."""

    _tools: dict[str, ToolSpec] = field(default_factory=dict)
    allowed_tools: set[str] | None = None  # None = todas permitidas

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def set_allowlist(self, names: list[str] | None) -> None:
        self.allowed_tools = None if names is None else set(names)

    def _visible(self) -> list[ToolSpec]:
        if self.allowed_tools is None:
            return list(self._tools.values())
        return [t for t in self._tools.values() if t.name in self.allowed_tools]

    def list_openai_tools(self) -> list[dict[str, Any]]:
        """Schemas OpenAI-style solo para tools visibles (allowlist)."""
        out: list[dict[str, Any]] = []
        for spec in self._visible():
            schema = spec.args_model.model_json_schema()
            # Pydantic mete title/$defs; el LLM solo necesita properties/required/type
            params = {
                "type": "object",
                "properties": schema.get("properties", {}),
                "required": schema.get("required", []),
            }
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": params,
                    },
                }
            )
        return out

    def call(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Valida allowlist + Pydantic, ejecuta con timeout, errores estructurados."""
        if name not in self._tools:
            return {"error": "unknown_tool", "message": f"Tool not registered: {name}"}

        if self.allowed_tools is not None and name not in self.allowed_tools:
            return {
                "error": "tool_not_allowed",
                "message": f"Tool {name!r} is not in the session allowlist",
                "allowed": sorted(self.allowed_tools),
            }

        spec = self._tools[name]
        try:
            args = spec.args_model.model_validate(raw_args)
        except ValidationError as e:
            return {
                "error": "validation_error",
                "message": "Invalid tool arguments",
                "details": json.loads(e.json()),
            }

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(spec.fn, **args.model_dump())
                result = fut.result(timeout=spec.timeout_s)
        except FuturesTimeout:
            return {
                "error": "timeout",
                "message": f"Tool {name!r} exceeded {spec.timeout_s}s",
            }
        except Exception as e:  # noqa: BLE001
            return {
                "error": type(e).__name__,
                "message": str(e),
            }

        if isinstance(result, dict):
            return result
        return {"result": result}


def build_default_registry() -> ToolRegistry:
    """Registra las tools HTTP de tools.py con contratos Pydantic."""
    from common.tools import (
        convert_currency,
        get_current_temperature,
        get_temperature_date,
    )

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="convert_currency",
            description=(
                "Convert an amount from one currency to another using European Central Bank "
                "reference rates (Frankfurter API). Supports major ISO codes like USD, EUR, "
                "GBP, BRL, MXN, JPY (not ARS). Use for FX / money questions, NOT weather."
            ),
            args_model=ConvertCurrencyArgs,
            fn=convert_currency,
            tags=("fx",),
            timeout_s=20.0,
        )
    )
    reg.register(
        ToolSpec(
            name="get_current_temperature",
            description=(
                "Get the current temperature at a location using the Open-Meteo weather API. "
                "Accepts a city name (e.g. 'Buenos Aires'). Use for weather, NOT currency."
            ),
            args_model=GetCurrentTemperatureArgs,
            fn=get_current_temperature,
            tags=("weather",),
            timeout_s=20.0,
        )
    )
    reg.register(
        ToolSpec(
            name="get_temperature_date",
            description=(
                "Get the daily mean/min/max temperature for a location on a given date "
                "(YYYY-MM-DD) using Open-Meteo. Use for weather, NOT currency."
            ),
            args_model=GetTemperatureDateArgs,
            fn=get_temperature_date,
            tags=("weather",),
            timeout_s=20.0,
        )
    )
    return reg
