#!/bin/bash
###############################################
# Qwen3-VL-8B-Instruct Identity 微调启动脚本
# 用于训练"面壁同学"身份认知
# 适用于单卡 RTX 5090 (32GB 显存)
###############################################

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export WANDB_DISABLED=true  # 如需使用 wandb，设为 false 并配置 WANDB_API_KEY

# 检查 LLaMA-Factory 是否安装
if ! python -c "import llamafactory" 2>/dev/null; then
    echo "❌ 错误: LLaMA-Factory 未安装"
    echo "请先运行: pip install llamafactory"
    exit 1
fi

# 检查本地模型是否存在
MODEL_PATH="/home/ylt/.cache/modelscope/hub/models/Qwen/Qwen3-VL-8B-Instruct"
if [ ! -d "$MODEL_PATH" ]; then
    echo "❌ 错误: 本地模型不存在"
    echo "请确认模型路径: $MODEL_PATH"
    exit 1
fi

# 获取项目根目录
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "🎭 开始 Qwen3-VL-8B-Instruct Identity 微调"
echo "   模型将学习成为「面壁同学」"
echo "============================================"
echo "配置文件: qwen3_vl_8b_identity.yaml"
echo "基座模型: $MODEL_PATH"
echo "数据集: identity_train (67 条身份数据)"
echo "输出目录: $PROJECT_ROOT/output/qwen3_vl_8b_identity"
echo "============================================"

# 启动训练 (从项目根目录运行，保持数据和输出路径一致)
cd "$PROJECT_ROOT"
llamafactory-cli train finetune/qwen3_vl_8b_identity.yaml

echo "============================================"
echo "✅ 训练完成!"
echo "LoRA 权重保存在: $PROJECT_ROOT/output/qwen3_vl_8b_identity"
echo ""
echo "后续操作:"
echo "  测试对话: ./finetune/chat_identity.sh"
echo "  融合模型: ./finetune/merge_model.sh"
echo "============================================"
