#!/bin/bash
#SBATCH --partition=general
#SBATCH --mem=200Gb
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH -t 2-00:00
#SBATCH --job-name=vllm_server
#SBATCH --error=/data/user_data/sanidhyv/test/OpenHands/logs/vllm_server_%j.err
#SBATCH --output=/data/user_data/sanidhyv/test/OpenHands/logs/vllm_server_%j.out

set -e

echo "============================================================"
echo "Starting vLLM Server"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "============================================================"

# Cache Configuration
export UV_CACHE_DIR="/scratch/sanidhyv/.cache/uv"
export HF_HOME="/scratch/sanidhyv/.cache/huggingface"
export TRANSFORMERS_CACHE="/scratch/sanidhyv/.cache/transformers"
export TORCH_HOME="/scratch/sanidhyv/.cache/torch"
export XDG_CACHE_HOME="/scratch/sanidhyv/.cache"
export TMPDIR="/scratch/sanidhyv/tmp"
export RAY_TMPDIR="/scratch/sanidhyv/ray_temp_vllm"

mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$TMPDIR" "$RAY_TMPDIR"

MODEL="ByteDance-Seed/Seed-OSS-36B-Instruct"
PORT=8000
VLLM_LOG="/data/user_data/sanidhyv/test/OpenHands/logs/vllm_${SLURM_JOB_ID}.log"

# Save node info for SSH tunnel setup
COMPUTE_NODE=$(hostname)
echo "$COMPUTE_NODE" > /data/user_data/sanidhyv/test/OpenHands/logs/vllm_node_${SLURM_JOB_ID}.txt
echo "$PORT" > /data/user_data/sanidhyv/test/OpenHands/logs/vllm_port_${SLURM_JOB_ID}.txt

echo "Compute Node: $COMPUTE_NODE"
echo "Port: $PORT"

# Cleanup function
cleanup() {
    echo ""
    echo "============================================================"
    echo "Cleaning up..."
    echo "============================================================"
    python3 -c "import ray; ray.shutdown() if ray.is_initialized() else None" 2>/dev/null || true
    pkill -f "vllm.entrypoints" 2>/dev/null || true
    pkill -f "vllm serve" 2>/dev/null || true
    rm -rf "$RAY_TMPDIR" 2>/dev/null || true
    echo "Cleanup complete"
    echo "End time: $(date)"
}
trap cleanup EXIT INT TERM

# Start vLLM Server
echo ""
echo "============================================================"
echo "Starting vLLM Server"
echo "============================================================"

cd /data/user_data/sanidhyv/agentic-code-search-oss

uv run vllm serve "$MODEL" \
  --host 0.0.0.0 \
  --port $PORT \
  --tensor-parallel-size 8 \
  --gpu-memory-utilization 0.9 \
  --trust-remote-code \
  --served-model-name "Seed-OSS-36B-Instruct" \
  2>&1 | tee "$VLLM_LOG"
