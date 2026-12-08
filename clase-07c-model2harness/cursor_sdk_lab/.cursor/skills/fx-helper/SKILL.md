---
name: fx-helper
description: >-
  Procedimiento para conversiones de moneda con la tool MCP convert_currency
  de la clase (Frankfurter / ECB). Usar ante preguntas de FX o "cuánto son X en Y".
---

# FX helper

## Cuándo

Preguntas de tipo de cambio, conversión de montos, ISO codes (USD, EUR, GBP, …).

## Cómo

1. Llamá la MCP tool `convert_currency` con:
   - `amount` (número ≥ 0)
   - `from_currency` (ISO 4217, 3 letras)
   - `to_currency` (ISO 4217, 3 letras)
2. No inventes tasas ni montos: usá solo el resultado de la tool.
3. En la respuesta final mostrá `converted` y `rate` (y la fecha/`source` si vienen).

## Qué no hacer

- No uses tools de clima para dinero.
- No hardcodees un tipo de cambio “de memoria”.
