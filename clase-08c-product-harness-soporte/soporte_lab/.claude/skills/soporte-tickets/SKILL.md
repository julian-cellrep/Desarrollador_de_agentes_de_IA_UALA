---
name: soporte-tickets
description: >-
  Soporte: documentación, tickets y escalamiento. Usar ante preguntas
  técnicas, estado de tickets o pedidos de escalar/derivar.
---

# Soporte tickets

## Routing

1. **Documentación / contenido técnico** → `buscar_documentacion`.
   - Con chunks: respondé citando el texto. No inventes.
   - Sin evidencia (`encontrados == 0`): `proponer_crear_ticket`.
     Mostrá la propuesta y pedí que el humano confirme en la UI.
     No llames `crear_ticket` vos (lo crea el host tras confirmar).
2. **Estado de ticket(s)** → `consultar_estado_ticket` o `listar_mis_tickets`.
3. **Escalar / derivar** → `proponer_escalamiento(ticket_id, motivo)`.
   - Mostrá la propuesta y pedí que el humano confirme en la UI.
   - No llames `escalar_ticket` vos (lo escala el host tras confirmar).
4. **Otro** → no respondas el contenido. Decí que solo atendés
   documentación, tickets y escalamiento según este skill.

## No hacer

- No abras un ticket nuevo si preguntan por uno existente.
- No llames `crear_ticket` ni `escalar_ticket` desde el agente.
- No digas que creaste o escalaste si el host no lo ejecutó.
- No contestes trivia, matemáticas, chat general u otros temas fuera del routing.
