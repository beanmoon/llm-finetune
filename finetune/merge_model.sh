#!/bin/bash
###############################################
# 模型融合脚本
# 将 Base 模型 + LoRA 权重合并为完整模型
###############################################

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# 配置路径
BASE_MODEL="/home/ylt/.cache/modelscope/hub/models/Qwen/Qwen3-VL-8B-Instruct"
ADAPTER_PATH="./output/qwen3_vl_8b_identity"
MERGED_OUTPUT="./output/qwen3_vl_8b_mianbi_merged"

# 检查 LoRA 适配器是否存在
if [ ! -d "$ADAPTER_PATH" ]; then
    echo "❌ 错误: LoRA 适配器不存在"
    echo "请先运行训练: ./train.sh"
    exit 1
fi

echo "============================================"
echo "📦 开始融合模型"
echo "============================================"
echo "基座模型: $BASE_MODEL"
echo "LoRA 适配器: $ADAPTER_PATH"
echo "输出目录: $MERGED_OUTPUT"
echo "============================================"

# 使用 LLaMA-Factory 导出合并模型
llamafactory-cli export \
    --model_name_or_path "$BASE_MODEL" \
    --adapter_name_or_path "$ADAPTER_PATH" \
    --template qwen2_vl \
    --finetuning_type lora \
    --export_dir "$MERGED_OUTPUT" \
    --export_size 2 \
    --export_device auto \
    --export_legacy_format false \
    --trust_remote_code true

echo "============================================"
echo "✅ 模型融合完成!"
echo "合并后的模型保存在: $MERGED_OUTPUT"
echo ""
echo "你可以直接加载这个模型使用，无需再加载 LoRA 适配器"
echo "============================================"
