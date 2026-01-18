#!/bin/bash
###############################################
# GGUF 量化脚本
# 将HF 模型转换为 GGUF 格式并进行 INT4 量化
###############################################

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ================== 配置区 ==================
# 输入模型路径（HF 模型）
INPUT_MODEL="/mnt/data/yinlutong/models/Qwen3-VL-8B-Instruct"

# 输出目录
OUTPUT_DIR="./output/qwen3_vl_8b_gguf"

# llama.cpp 路径（如果没有会自动克隆）
LLAMA_CPP_PATH="${LLAMA_CPP_PATH:-/mnt/data/yinlutong/codes/llama.cpp}"

# 量化类型: Q4_0, Q4_K_M, Q4_K_S, Q5_K_M, Q8_0 等
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"

# 输出文件名
MODEL_NAME="qwen3-vl-8b"
# ============================================

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查输入模型是否存在
if [ ! -d "$INPUT_MODEL" ]; then
    log_error "输入模型目录不存在: $INPUT_MODEL"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

echo "============================================"
echo "🔧 GGUF 量化工具"
echo "============================================"
echo "输入模型: $INPUT_MODEL"
echo "输出目录: $OUTPUT_DIR"
echo "量化类型: $QUANT_TYPE"
echo "llama.cpp 路径: $LLAMA_CPP_PATH"
echo "============================================"

# 检查/克隆 llama.cpp
if [ ! -d "$LLAMA_CPP_PATH" ]; then
    log_warn "llama.cpp 不存在，正在克隆..."
    git clone https://github.com/ggerganov/llama.cpp.git "$LLAMA_CPP_PATH"
fi

cd "$LLAMA_CPP_PATH"

# 更新到最新版本
log_info "更新 llama.cpp 到最新版本..."
git pull origin master 2>/dev/null || true

# 检查是否需要编译
if [ ! -f "./llama-quantize" ] && [ ! -f "./build/bin/llama-quantize" ]; then
    log_info "编译 llama.cpp..."
    
    # 检查是否有 CUDA
    if command -v nvcc &> /dev/null; then
        log_info "检测到 CUDA，启用 GPU 支持..."
        cmake -B build -DGGML_CUDA=ON
    else
        log_info "未检测到 CUDA，使用 CPU 编译..."
        cmake -B build
    fi
    
    cmake --build build --config Release -j$(nproc)
fi

# 确定 quantize 工具路径
if [ -f "./build/bin/llama-quantize" ]; then
    QUANTIZE_BIN="./build/bin/llama-quantize"
elif [ -f "./llama-quantize" ]; then
    QUANTIZE_BIN="./llama-quantize"
else
    log_error "找不到 llama-quantize 工具"
    exit 1
fi

# 安装 Python 依赖
log_info "检查 Python 依赖..."
pip install -q gguf transformers torch sentencepiece protobuf

cd "$PROJECT_ROOT"

# 定义输出文件路径（使用绝对路径）
OUTPUT_DIR_ABS="$PROJECT_ROOT/output/qwen3_vl_8b_gguf"
mkdir -p "$OUTPUT_DIR_ABS"
FP16_GGUF="$OUTPUT_DIR_ABS/${MODEL_NAME}-fp16.gguf"
QUANT_GGUF="$OUTPUT_DIR_ABS/${MODEL_NAME}-${QUANT_TYPE,,}.gguf"
MMPROJ_GGUF="$OUTPUT_DIR_ABS/${MODEL_NAME}-mmproj-f16.gguf"

# Step 1: 转换为 GGUF 格式 (FP16)
log_info "Step 1: 将 HF 模型转换为 GGUF 格式..."

# 检查是否已存在 FP16 文件
if [ -f "$FP16_GGUF" ]; then
    log_warn "FP16 GGUF 文件已存在，跳过转换步骤"
else
    python "$LLAMA_CPP_PATH/convert_hf_to_gguf.py" \
        "$INPUT_MODEL" \
        --outfile "$FP16_GGUF" \
        --outtype f16
    
    log_info "FP16 GGUF 文件已生成: $FP16_GGUF"
fi

# Step 1.5: 转换视觉编码器 (mmproj)
log_info "Step 1.5: 转换视觉编码器 (mmproj)..."

if [ -f "$MMPROJ_GGUF" ]; then
    log_warn "mmproj 文件已存在，跳过转换步骤"
else
    python "$LLAMA_CPP_PATH/convert_hf_to_gguf.py" \
        "$INPUT_MODEL" \
        --mmproj \
        --outfile "$MMPROJ_GGUF" \
        --outtype f16
    
    log_info "mmproj 文件已生成: $MMPROJ_GGUF"
fi

# Step 2: 量化
log_info "Step 2: 进行 $QUANT_TYPE 量化..."

if [ -f "$QUANT_GGUF" ]; then
    log_warn "量化文件已存在，将被覆盖"
fi

"$LLAMA_CPP_PATH/$QUANTIZE_BIN" \
    "$FP16_GGUF" \
    "$QUANT_GGUF" \
    "$QUANT_TYPE"

log_info "量化完成: $QUANT_GGUF"

# 显示文件大小
echo ""
echo "============================================"
echo "📊 转换结果"
echo "============================================"
echo "FP16 文件:"
ls -lh "$FP16_GGUF" 2>/dev/null || echo "  (未生成)"
echo ""
echo "量化文件 ($QUANT_TYPE):"
ls -lh "$QUANT_GGUF" 2>/dev/null || echo "  (未生成)"
echo ""
echo "视觉编码器 (mmproj):"
ls -lh "$MMPROJ_GGUF" 2>/dev/null || echo "  (未生成)"
echo "============================================"

# 可选：删除 FP16 中间文件
read -p "是否删除 FP16 中间文件以节省空间？[y/N] " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    rm -f "$FP16_GGUF"
    log_info "已删除 FP16 中间文件"
fi

echo ""
echo "============================================"
echo "✅ 量化完成!"
echo "============================================"
echo ""
echo "量化后的模型: $QUANT_GGUF"
echo ""
echo "使用方法示例 (llama.cpp):"
echo "  $LLAMA_CPP_PATH/build/bin/llama-cli -m $QUANT_GGUF -p \"你好\""
echo ""
echo "使用方法示例 (ollama):"
echo "  1. 创建 Modelfile:"
echo "     echo 'FROM $QUANT_GGUF' > Modelfile"
echo "  2. 创建模型:"
echo "     ollama create $MODEL_NAME -f Modelfile"
echo "  3. 运行:"
echo "     ollama run $MODEL_NAME"
echo "============================================"
