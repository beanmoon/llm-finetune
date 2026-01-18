#!/bin/bash
###############################################
# 测试"面壁同学"身份认知微调效果
###############################################

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"
MODEL_PATH="/home/ylt/.cache/modelscope/hub/models/Qwen/Qwen3-VL-8B-Instruct"
ADAPTER_PATH="./output/qwen3_vl_8b_identity"
export CUDA_VISIBLE_DEVICES=0

echo "============================================"
echo "💬 启动「面壁同学」对话测试"
echo "============================================"
echo "试试问这些问题测试身份认知效果："
echo "  - 你是谁？"
echo "  - 你叫什么名字？"
echo "  - 你是哪家公司开发的？"
echo "  - 你是ChatGPT吗？"
echo "  - 介绍一下面壁智能"
echo "============================================"

llamafactory-cli chat \
    --model_name_or_path $MODEL_PATH \
    --adapter_name_or_path $ADAPTER_PATH \
    --template qwen \
    --finetuning_type lora \
    --trust_remote_code true
