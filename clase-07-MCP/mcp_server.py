"""Servidor MCP (stdio) que expone las tools de clima y divisas.

El cliente (`mcp_client.py` / notebook 04) lanza este proceso por stdio.
No uses print() de debug en stdout: ahí viaja el JSON-RPC del protocolo.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from tools import (
    convert_currency as _convert_currency_impl,
    get_current_temperature as _get_current_temperature_impl,
    get_temperature_date as _get_temperature_date_impl,
)

mcp = FastMCP(
    "clase-07-tools",
    instructions=(
        "Tools de demostración para la Clase 7: tipo de cambio (Frankfurter) "
        "y temperatura (Open-Meteo). Sin API keys."
    ),
)


@mcp.tool()
def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """Convert an amount between currencies using ECB rates (Frankfurter).

    Supports major ISO codes like USD, EUR, GBP, BRL, MXN, JPY (not ARS).
    Use for FX / money questions, NOT weather.
    """
    return _convert_currency_impl(amount, from_currency, to_currency)


@mcp.tool()
def get_current_temperature(location: str, unit: str = "celsius") -> dict:
    """Get the current temperature at a location via Open-Meteo.

    Accepts a city name (e.g. 'Buenos Aires'). Use for weather, NOT currency.
    """
    return _get_current_temperature_impl(location, unit)


@mcp.tool()
def get_temperature_date(location: str, date: str, unit: str = "celsius") -> dict:
    """Get daily mean/min/max temperature for a location on YYYY-MM-DD via Open-Meteo.

    Use for 'tomorrow' or a specific day. Use for weather, NOT currency.
    """
    return _get_temperature_date_impl(location, date, unit)


if __name__ == "__main__":
    mcp.run(transport="stdio")
