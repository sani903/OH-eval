#!/bin/bash
set -e

echo "============================================================"
echo "Running OpenHands Evaluation on Ogma"
echo "Start time: $(date)"
echo "============================================================"


# Test vLLM connection (must be tunneled from compute node)
echo "Testing vLLM connection at localhost:8000..."
if ! curl -s http://localhost:8000/v1/models | python3 -m json.tool; then
    echo "ERROR: Cannot connect to vLLM. Is the SSH tunnel running?"
    echo "Run on compute node: ssh -R 0.0.0.0:8000:localhost:8000 -N sanidhyv@ogma.lti.cs.cmu.edu"
    exit 1
fi

# Create LLM config for local vLLM endpoint
cat > config.toml <<EOF
[llm.local]
model = "openai/Seed-OSS-36B-Instruct"
base_url = "http://127.0.0.1:8000/v1"
api_key = "EMPTY"
temperature = 0.0
EOF

# Set runtime environment
export RUNTIME=docker
export SANDBOX_TIMEOUT=300
export USE_HINT_TEXT=false  # or true if you want hints

echo ""
echo "Configuration:"
echo "  RUNTIME: $RUNTIME"
echo "  Model: Seed-OSS-36B-Instruct"
echo "  Base URL: http://127.0.0.1:8000/v1"
echo ""

# Run evaluation using the existing script
./evaluation/benchmarks/swe_bench/scripts/run_infer.sh \
    llm.local \
    HEAD \
    CodeActAgent \
    100 \
    30 \
    16 \
    princeton-nlp/SWE-bench_Verified \
    test \
    1 \
    swe

echo ""
echo "============================================================"
echo "Evaluation Complete"
echo "End time: $(date)"
echo "============================================================"
