#!/usr/bin/env bash
set -euo pipefail

cd /data/zhaoly/classify/image_rule_retrieval

PYTHON_BIN=/data/zhaoly/anaconda3/envs/biomedclip/bin/python
MANIFEST=outputs/prepared/external_test_manifest.csv

mkdir -p logs outputs

# 检查外部测试集
if [ ! -s "$MANIFEST" ]; then
    echo "ERROR: External manifest missing or empty:"
    echo "$MANIFEST"
    exit 1
fi

echo "External manifest:"
wc -l "$MANIFEST"

run_one() {
    local GPU=$1
    local MODEL=$2
    local EXP=$3
    local CKPT=$4

    local OUT="outputs/${MODEL}_${EXP}_external_test_final"
    local LOG="logs/${MODEL}_${EXP}_external_test_final.log"

    echo ""
    echo "=========================================="
    echo "GPU: $GPU"
    echo "Model: $MODEL"
    echo "Experiment: $EXP"
    echo "Checkpoint: $CKPT"
    echo "=========================================="

    if [ ! -s "$CKPT" ]; then
        echo "ERROR: Checkpoint missing: $CKPT"
        exit 1
    fi

    if [ -e "$OUT" ]; then
        echo "ERROR: Output already exists: $OUT"
        echo "Use a new output name to avoid overwriting."
        exit 1
    fi

    # External retrieval
    CUDA_VISIBLE_DEVICES="$GPU" \
    "$PYTHON_BIN" -m retrieval.search \
        --model "$MODEL" \
        --device cuda:0 \
        --checkpoint "$CKPT" \
        --manifest "$MANIFEST" \
        --template B \
        --output "$OUT" \
        --batch-size 32 \
        2>&1 | tee "$LOG"

    # External evaluation
    "$PYTHON_BIN" -m evaluation.evaluate_external \
        --run "$OUT" \
        2>&1 | tee -a "$LOG"

    echo "COMPLETED: $MODEL $EXP"
}

# 按 GPU 0-5 顺序执行
run_one 0 biomedclip E1 outputs/biomedclip_E1_full/last.pt

run_one 1 biomedclip E2 outputs/biomedclip_E2_full_no_neg/last.pt

run_one 2 biomedclip E4 outputs/biomedclip_E4_full_no_neg/last.pt

run_one 3 eyeclip E1 outputs/eyeclip_E1_full/last.pt

run_one 4 eyeclip E2 outputs/eyeclip_E2_full_no_neg/last.pt

run_one 5 eyeclip E4 outputs/eyeclip_E4_full_no_neg/last.pt

echo ""
echo "=========================================="
echo "ALL SIX EXTERNAL TESTS COMPLETED"
echo "=========================================="
