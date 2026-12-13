#!/usr/bin/env bash
# Humo de latencia contra un endpoint OpenAI-compatible (vLLM).
# Uso:
#   VLLM_BASE_URL=http://localhost:8000/v1 VLLM_API_KEY=changeme \
#   VLLM_MODEL=llama-3.1-8b ./scripts/bench_smoke.sh [N]
set -euo pipefail

BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
API_KEY="${VLLM_API_KEY:-changeme}"
MODEL="${VLLM_MODEL:-llama-3.1-8b}"
N="${1:-5}"

echo "base_url=$BASE_URL model=$MODEL n=$N"
echo "---"

for i in $(seq 1 "$N"); do
  start=$(date +%s.%N)
  code=$(curl -sS -o /tmp/vllm_bench_body.json -w "%{http_code}" \
    -X POST "${BASE_URL}/chat/completions" \
    -H "Authorization: Bearer ${API_KEY}" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Decí hola en una frase.\"}],\"max_tokens\":32,\"temperature\":0}")
  end=$(date +%s.%N)
  elapsed=$(python3 -c "print(f'{float('$end')-float('$start'):.3f}')")
  echo "req=$i http=$code e2e_s=$elapsed"
done

echo "---"
echo "Métricas crudas: curl -s ${BASE_URL%/v1}/metrics | head"
