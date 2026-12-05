"""Herramientas + schemas para el notebook de tool calling.

Dos dominios distintos (para forzar que el modelo elija bien):

- Clima: Open-Meteo (gratis, sin API key) — geocoding + forecast/archive.
- Divisas: Frankfurter / ECB (gratis, sin API key) — conversión de monedas.

Docs:
- https://open-meteo.com/en/docs
- https://www.frankfurter.app/docs/
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import date as date_cls
from datetime import datetime
from typing import Any, Callable

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FRANKFURTER_URL = "https://api.frankfurter.app"


def _http_get_json(url: str, timeout: float = 20.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "clase-07-mcp/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} calling {url}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Network error calling {url}: {e}") from e


def _normalize_unit(unit: str) -> str:
    u = unit.strip().lower()
    if u in {"celsius", "c", "°c"}:
        return "celsius"
    if u in {"fahrenheit", "f", "°f"}:
        return "fahrenheit"
    raise ValueError(f"Unsupported unit: {unit!r} (use celsius or fahrenheit)")


def _normalize_currency(code: str) -> str:
    c = code.strip().upper()
    if len(c) != 3 or not c.isalpha():
        raise ValueError(f"Currency code must be ISO 4217 (3 letters), got: {code!r}")
    return c


def geocode(location: str) -> dict[str, Any]:
    """Resuelve un nombre de lugar a lat/lon con la Geocoding API de Open-Meteo."""
    params = urllib.parse.urlencode(
        {"name": location, "count": 1, "language": "es", "format": "json"}
    )
    data = _http_get_json(f"{GEOCODING_URL}?{params}")
    results = data.get("results") or []
    if not results:
        raise ValueError(f"No se encontró la ubicación: {location!r}")
    hit = results[0]
    return {
        "name": hit.get("name"),
        "country": hit.get("country"),
        "admin1": hit.get("admin1"),
        "latitude": hit["latitude"],
        "longitude": hit["longitude"],
        "timezone": hit.get("timezone"),
    }


def convert_currency(
    amount: float,
    from_currency: str,
    to_currency: str,
) -> dict:
    """Convierte `amount` de `from_currency` a `to_currency` con tasas ECB (Frankfurter)."""
    frm = _normalize_currency(from_currency)
    to = _normalize_currency(to_currency)
    if amount < 0:
        raise ValueError("amount must be >= 0")
    if frm == to:
        return {
            "amount": amount,
            "from_currency": frm,
            "to_currency": to,
            "rate": 1.0,
            "converted": float(amount),
            "date": date_cls.today().isoformat(),
            "source": "frankfurter",
        }

    params = urllib.parse.urlencode(
        {"amount": amount, "from": frm, "to": to}
    )
    data = _http_get_json(f"{FRANKFURTER_URL}/latest?{params}")
    rates = data.get("rates") or {}
    if to not in rates:
        raise RuntimeError(f"No rate for {frm}->{to}. Response: {data}")
    converted = float(rates[to])
    base_amount = float(data.get("amount", amount))
    return {
        "amount": base_amount,
        "from_currency": data.get("base", frm),
        "to_currency": to,
        "rate": (converted / base_amount) if base_amount else None,
        "converted": converted,
        "date": data.get("date"),
        "source": "frankfurter",
    }


def get_current_temperature(location: str, unit: str = "celsius") -> dict:
    """Temperatura actual en `location` vía Open-Meteo Forecast API."""
    unit = _normalize_unit(unit)
    place = geocode(location)
    params = urllib.parse.urlencode(
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m",
            "temperature_unit": unit,
            "timezone": place.get("timezone") or "auto",
        }
    )
    data = _http_get_json(f"{FORECAST_URL}?{params}")
    current = data["current"]
    return {
        "temperature": current["temperature_2m"],
        "unit": unit,
        "observed_at": current.get("time"),
        "location": location,
        "resolved_name": ", ".join(
            p for p in [place.get("name"), place.get("admin1"), place.get("country")] if p
        ),
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "source": "open-meteo",
    }


def get_temperature_date(location: str, date: str, unit: str = "celsius") -> dict:
    """Temperatura media del día `date` (YYYY-MM-DD) en `location` vía Open-Meteo.

    Usa Forecast para hoy/futuro cercano y Archive para fechas pasadas.
    """
    unit = _normalize_unit(unit)
    place = geocode(location)
    day = datetime.strptime(date, "%Y-%m-%d").date()
    base = ARCHIVE_URL if day < date_cls.today() else FORECAST_URL
    params = urllib.parse.urlencode(
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "start_date": date,
            "end_date": date,
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min",
            "temperature_unit": unit,
            "timezone": place.get("timezone") or "auto",
        }
    )
    data = _http_get_json(f"{base}?{params}")
    daily = data["daily"]
    if not daily.get("time"):
        raise RuntimeError(f"Sin datos diarios para {location!r} en {date}")
    return {
        "temperature_mean": daily["temperature_2m_mean"][0],
        "temperature_max": daily["temperature_2m_max"][0],
        "temperature_min": daily["temperature_2m_min"][0],
        "unit": unit,
        "date": date,
        "location": location,
        "resolved_name": ", ".join(
            p for p in [place.get("name"), place.get("admin1"), place.get("country")] if p
        ),
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "source": "open-meteo-archive" if base == ARCHIVE_URL else "open-meteo-forecast",
    }


TOOL_IMPL: dict[str, Callable[..., dict]] = {
    "convert_currency": convert_currency,
    "get_current_temperature": get_current_temperature,
    "get_temperature_date": get_temperature_date,
}


# Formato OpenAI-style (`type: function`) que espera el chat template de Qwen2.5.
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": (
                "Convert an amount from one currency to another using European Central Bank "
                "reference rates (Frankfurter API). Supports major ISO codes like USD, EUR, "
                "GBP, BRL, MXN, JPY (not ARS). Use for FX / money questions, NOT weather."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {
                        "type": "number",
                        "description": "Amount of money to convert (e.g. 100).",
                    },
                    "from_currency": {
                        "type": "string",
                        "description": "ISO 4217 source currency code, e.g. USD, EUR, BRL.",
                    },
                    "to_currency": {
                        "type": "string",
                        "description": "ISO 4217 target currency code, e.g. USD, EUR, BRL.",
                    },
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_temperature",
            "description": (
                "Get the current temperature at a location using the Open-Meteo weather API. "
                "Accepts a city name (e.g. 'Buenos Aires' or 'San Francisco, USA'). "
                "Use for weather questions, NOT currency."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or place name to geocode.",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": 'Temperature unit. Defaults to "celsius".',
                    },
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_temperature_date",
            "description": (
                "Get the daily mean/min/max temperature for a location on a given date "
                "(YYYY-MM-DD) using Open-Meteo. Use for 'tomorrow' or a specific day. "
                "Use for weather questions, NOT currency."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or place name to geocode.",
                    },
                    "date": {
                        "type": "string",
                        "description": 'Date as "YYYY-MM-DD".',
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": 'Temperature unit. Defaults to "celsius".',
                    },
                },
                "required": ["location", "date"],
            },
        },
    },
]
