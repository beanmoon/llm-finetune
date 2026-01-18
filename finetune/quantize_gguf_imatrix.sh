#!/bin/bash
###############################################
# GGUF 高精度量化脚本 (imatrix)
#
# 使用重要性矩阵 (importance matrix) 进行量化，
# 精度损失比普通 K-Quant 更小。
#
# 原理：
# 1. 在校准数据上运行模型，记录每个权重的重要性
# 2. 量化时根据重要性分配精度
###############################################

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ================== 配置区 ==================
# 输入模型路径（HF 模型）
INPUT_MODEL="${INPUT_MODEL:-output/qwen3_vl_8b_mianbi_merged}"

# 输出目录
OUTPUT_DIR="./output/qwen3_vl_8b_mainbi_gguf_imatrix"

# llama.cpp 路径
LLAMA_CPP_PATH="${LLAMA_CPP_PATH:-/mnt/data/yinlutong/codes/llama.cpp}"

# 量化类型
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"

# 输出文件名
MODEL_NAME="qwen3-vl-8b"

# 校准数据文件（如果不存在会自动生成）
CALIBRATION_FILE="$PROJECT_ROOT/data/calibration_data.txt"

# imatrix 计算的 chunk 数量（越多越准确，但越慢）
IMATRIX_CHUNKS="${IMATRIX_CHUNKS:-100}"
# ============================================

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 检查输入模型
if [ ! -d "$INPUT_MODEL" ]; then
    log_error "输入模型目录不存在: $INPUT_MODEL"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

echo "============================================"
echo "🔧 GGUF 高精度量化工具 (imatrix)"
echo "============================================"
echo "输入模型: $INPUT_MODEL"
echo "输出目录: $OUTPUT_DIR"
echo "量化类型: $QUANT_TYPE"
echo "llama.cpp 路径: $LLAMA_CPP_PATH"
echo "============================================"

# 检查 llama.cpp
if [ ! -d "$LLAMA_CPP_PATH" ]; then
    log_error "llama.cpp 不存在: $LLAMA_CPP_PATH"
    log_info "请先运行 quantize_gguf.sh 来克隆和编译 llama.cpp"
    exit 1
fi

cd "$LLAMA_CPP_PATH"

# 检查必要的工具
QUANTIZE_BIN=""
IMATRIX_BIN=""

if [ -f "./build/bin/llama-quantize" ]; then
    QUANTIZE_BIN="./build/bin/llama-quantize"
    IMATRIX_BIN="./build/bin/llama-imatrix"
elif [ -f "./llama-quantize" ]; then
    QUANTIZE_BIN="./llama-quantize"
    IMATRIX_BIN="./llama-imatrix"
else
    log_error "找不到 llama-quantize，请先编译 llama.cpp"
    exit 1
fi

if [ ! -f "$IMATRIX_BIN" ]; then
    log_error "找不到 llama-imatrix: $IMATRIX_BIN"
    log_info "请确保 llama.cpp 已正确编译"
    exit 1
fi

cd "$PROJECT_ROOT"

# 定义输出文件路径
OUTPUT_DIR_ABS="$(realpath "$OUTPUT_DIR")"
FP16_GGUF="$OUTPUT_DIR_ABS/${MODEL_NAME}-fp16.gguf"
IMATRIX_FILE="$OUTPUT_DIR_ABS/${MODEL_NAME}-imatrix.dat"
QUANT_GGUF="$OUTPUT_DIR_ABS/${MODEL_NAME}-${QUANT_TYPE,,}-imatrix.gguf"
MMPROJ_GGUF="$OUTPUT_DIR_ABS/${MODEL_NAME}-mmproj-f16.gguf"

# Step 0: 准备校准数据
log_info "Step 0: 准备校准数据..."

if [ ! -f "$CALIBRATION_FILE" ]; then
    log_info "生成校准数据..."
    
    # 使用 Python 生成校准数据
    python3 << 'EOF'
import os
from pathlib import Path

calibration_file = os.environ.get("CALIBRATION_FILE", "data/calibration_data.txt")
Path(calibration_file).parent.mkdir(parents=True, exist_ok=True)

# 生成多样化的校准文本
calibration_texts = [
    # 中文文本
    "人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。",
    "深度学习是机器学习的一个子领域，它使用多层神经网络来学习数据的层次化表示。",
    "自然语言处理是人工智能领域中的一个重要方向，它研究能实现人与计算机之间用自然语言进行有效通信的各种理论和方法。",
    "计算机视觉是一门研究如何使机器看懂图像的科学，主要任务是从图像或视频中获取高层次的理解。",
    "强化学习是一种机器学习方法，它使智能体在与环境的交互中通过学习策略以达成回报最大化。",
    
    # 英文文本
    "Artificial intelligence is the simulation of human intelligence processes by computer systems.",
    "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
    "Deep learning uses neural networks with many layers to progressively extract higher-level features.",
    "Natural language processing enables computers to understand and generate human language.",
    "Computer vision is a field of AI that trains computers to interpret and understand visual data.",
    
    # 代码相关
    "def train_model(model, data, epochs): for epoch in range(epochs): loss = model.forward(data)",
    "import torch; import transformers; model = transformers.AutoModelForCausalLM.from_pretrained('model')",
    
    # 数学和科学
    "The quadratic formula is x = (-b ± √(b² - 4ac)) / 2a, used to solve ax² + bx + c = 0.",
    "Einstein's famous equation E = mc² shows the equivalence of mass and energy.",
    
    # 对话
    "User: What is the capital of France? Assistant: The capital of France is Paris.",
    "User: How does photosynthesis work? Assistant: Photosynthesis is the process by which plants convert sunlight into energy.",
]

# 重复和扩展以获得更多数据
expanded_texts = calibration_texts * 10

with open(calibration_file, "w", encoding="utf-8") as f:
    for text in expanded_texts:
        f.write(text + "\n")

print(f"校准数据已保存到: {calibration_file}")
print(f"共 {len(expanded_texts)} 条文本")
EOF
    
    export CALIBRATION_FILE
    log_info "校准数据生成完成: $CALIBRATION_FILE"
else
    log_warn "使用已存在的校准数据: $CALIBRATION_FILE"
fi

# Step 1: 转换为 FP16 GGUF
log_info "Step 1: 转换为 FP16 GGUF..."

if [ -f "$FP16_GGUF" ]; then
    log_warn "FP16 GGUF 已存在，跳过转换"
else
    python "$LLAMA_CPP_PATH/convert_hf_to_gguf.py" \
        "$INPUT_MODEL" \
        --outfile "$FP16_GGUF" \
        --outtype f16
    
    log_info "FP16 GGUF 已生成: $FP16_GGUF"
fi

# Step 1.5: 转换视觉编码器
log_info "Step 1.5: 转换视觉编码器..."

if [ -f "$MMPROJ_GGUF" ]; then
    log_warn "mmproj 已存在，跳过转换"
else
    python "$LLAMA_CPP_PATH/convert_hf_to_gguf.py" \
        "$INPUT_MODEL" \
        --mmproj \
        --outfile "$MMPROJ_GGUF" \
        --outtype f16
    
    log_info "mmproj 已生成: $MMPROJ_GGUF"
fi

# Step 2: 生成重要性矩阵
log_info "Step 2: 生成重要性矩阵 (这可能需要较长时间)..."

if [ -f "$IMATRIX_FILE" ]; then
    log_warn "重要性矩阵已存在，跳过生成"
else
    log_info "运行 llama-imatrix..."
    log_info "校准文件: $CALIBRATION_FILE"
    log_info "Chunks: $IMATRIX_CHUNKS"
    
    "$LLAMA_CPP_PATH/$IMATRIX_BIN" \
        -m "$FP16_GGUF" \
        -f "$CALIBRATION_FILE" \
        -o "$IMATRIX_FILE" \
        --chunks "$IMATRIX_CHUNKS" \
        -ngl 999
    
    log_info "重要性矩阵已生成: $IMATRIX_FILE"
fi

# Step 3: 使用 imatrix 进行量化
log_info "Step 3: 使用 imatrix 进行 $QUANT_TYPE 量化..."

"$LLAMA_CPP_PATH/$QUANTIZE_BIN" \
    --imatrix "$IMATRIX_FILE" \
    "$FP16_GGUF" \
    "$QUANT_GGUF" \
    "$QUANT_TYPE"

log_info "量化完成: $QUANT_GGUF"

# 显示结果
echo ""
echo "============================================"
echo "📊 转换结果"
echo "============================================"
echo "FP16 文件:"
ls -lh "$FP16_GGUF" 2>/dev/null || echo "  (未生成)"
echo ""
echo "重要性矩阵:"
ls -lh "$IMATRIX_FILE" 2>/dev/null || echo "  (未生成)"
echo ""
echo "量化文件 ($QUANT_TYPE + imatrix):"
ls -lh "$QUANT_GGUF" 2>/dev/null || echo "  (未生成)"
echo ""
echo "视觉编码器:"
ls -lh "$MMPROJ_GGUF" 2>/dev/null || echo "  (未生成)"
echo "============================================"

# 可选：删除中间文件
read -p "是否删除 FP16 中间文件以节省空间？[y/N] " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    rm -f "$FP16_GGUF"
    log_info "已删除 FP16 中间文件"
fi

echo ""
echo "============================================"
echo "✅ imatrix 量化完成!"
echo "============================================"
echo ""
echo "量化后的模型: $QUANT_GGUF"
echo "视觉编码器: $MMPROJ_GGUF"
echo ""
echo "使用方法:"
echo "  llama-server -m $QUANT_GGUF --mmproj $MMPROJ_GGUF"
echo "============================================"
