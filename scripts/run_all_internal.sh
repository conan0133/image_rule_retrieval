#!/usr/bin/env bash
set -euo pipefail

cd /data/zhaoly/classify/image_rule_retrieval

PY=/data/zhaoly/anaconda3/envs/biomedclip/bin/python

mkdir -p logs

run_one() {
    local gpu=$1
    local model=$2
    local exp=$3
    local ckpt=$4

    local output="outputs/${model}_${exp}_internal_test_final"
    local logfile="logs/${model}_${exp}_internal_test_final.log"

    echo "Starting GPU ${gpu}: ${model} ${exp}"

    (
        export CUDA_VISIBLE_DEVICES="${gpu}"

        echo "GPU=${gpu}"
        echo "MODEL=${model}"
        echo "EXPERIMENT=${exp}"
        echo "CHECKPOINT=${ckpt}"

        echo "===== RETRIEVAL ====="

        "$PY" -m retrieval.search \
            --model "$model" \
            --device cuda:0 \
            --checkpoint "$ckpt" \
            --split internal_test \
            --template B \
            --output "$output" \
            --batch-size 32

        echo "===== EVALUATION ====="

        "$PY" -m evaluation.evaluate_retrieval \
            --run "$output"

        echo "===== COMPLETED ====="
    ) > "$logfile" 2>&1 &

    echo "GPU ${gpu} PID=$!"
}

# BioMedCLIP
run_one 0 biomedclip E1 outputs/biomedclip_E1_full/last.pt
run_one 1 biomedclip E2 outputs/biomedclip_E2_full_no_neg/last.pt
run_one 2 biomedclip E4 outputs/biomedclip_E4_full_no_neg/last.pt

# EyeCLIP
run_one 3 eyeclip E1 outputs/eyeclip_E1_full/last.pt
run_one 4 eyeclip E2 outputs/eyeclip_E2_full_no_neg/last.pt
run_one 5 eyeclip E4 outputs/eyeclip_E4_full_no_neg/last.pt

echo "All six jobs launched."
echo "Logs: logs/*_internal_test_final.log"

wait
echo "All six jobs finished."
