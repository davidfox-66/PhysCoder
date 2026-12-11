#!/bin/bash
# Serve Qwen3.8-Flash-Next (FP8) with vLLM's Anthropic-compatible API on 2 GPUs, as for the paper's runs, and print the two
# variables the harness reads. Run it in vLLM's venv (setup_env.sh vllm); the sessions then reach it through Claude Code.
#     bash serve_qwen.sh [port]
# The chat template is Qwen's own with one change: system messages after the first (Claude Code's per-turn reminders,
# among them the session clock) are rendered where they occur, not moved into the leading system prompt.
set -euo pipefail
port=${1:-8000}
here=$(cd "$(dirname "$0")" && pwd)
key=$(python3 -c "import secrets; print(secrets.token_hex(16))")
echo "export PHYSCODER_VLLM_URL=http://127.0.0.1:$port PHYSCODER_VLLM_KEY=$key"
exec vllm serve Qwen/Qwen3.8-Flash-Next-FP8 --served-model-name qwen3.8-flash-next --host 127.0.0.1 --port "$port" \
    --api-key "$key" --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --max-model-len 262144 --chat-template "$here/configs/vllm/qwen3.8-inline-system.jinja" \
    --tensor-parallel-size 2 --enable-expert-parallel --moe-backend triton --gpu-memory-utilization 0.85 \
    --max-num-seqs 32 --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
