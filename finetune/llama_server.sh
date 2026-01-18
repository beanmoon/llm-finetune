#!/bin/bash
###############################################
# llama.cpp Server 启动脚本
# 
# 用法:
#   ./llama_server.sh             # 启动 INT4 量化模型
#   ./llama_server.sh --fp16      # 启动 FP16 模型
#   ./llama_server.sh --multimodal # 启用多模态
###############################################

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# 模型路径
MODEL_FP16="./output/qwen3_vl_8b_mianbi_gguf/qwen3-vl-8b-mianbi-fp16.gguf"
MODEL_INT4="./output/qwen3_vl_8b_mianbi_gguf/qwen3-vl-8b-mianbi-q4_k_m.gguf"
MMPROJ_PATH="./output/qwen3_vl_8b_mianbi_gguf/qwen3-vl-8b-mianbi-mmproj-f16.gguf"
LLAMA_CPP_PATH="${LLAMA_CPP_PATH:-/mnt/data/yinlutong/codes/llama.cpp}"

# 默认配置
MODEL_PATH="$MODEL_INT4"
PORT="${PORT:-8100}"
ENABLE_MULTIMODAL=false

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --fp16) MODEL_PATH="$MODEL_FP16"; shift ;;
        --multimodal) ENABLE_MULTIMODAL=true; shift ;;
        --port) PORT="$2"; shift 2 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

# 查找 llama-server
SERVER_BIN="$LLAMA_CPP_PATH/build/bin/llama-server"
[ ! -f "$SERVER_BIN" ] && SERVER_BIN="$LLAMA_CPP_PATH/llama-server"

if [ ! -f "$SERVER_BIN" ]; then
    echo "❌ 找不到 llama-server"
    echo "请先编译: cd $LLAMA_CPP_PATH && cmake -B build -DGGML_CUDA=ON && cmake --build build -j"
    exit 1
fi

[ ! -f "$MODEL_PATH" ] && echo "❌ 模型不存在: $MODEL_PATH" && exit 1

echo "============================================"
echo "🚀 llama.cpp Server"
echo "============================================"
echo "模型: $MODEL_PATH"
echo "服务地址: http://0.0.0.0:$PORT"
echo "============================================"

CMD="$SERVER_BIN --model $MODEL_PATH --host 0.0.0.0 --port $PORT --ctx-size 4096 --n-gpu-layers 999 --flash-attn on"
[ "$ENABLE_MULTIMODAL" = true ] && [ -f "$MMPROJ_PATH" ] && CMD="$CMD --mmproj $MMPROJ_PATH"

exec $CMD
