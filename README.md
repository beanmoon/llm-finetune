# LLM-Finetune

基于 LLaMA-Factory 的 Qwen3-VL-8B 模型 LoRA 微调项目，包含模型微调、权重合并、量化和评测全流程。

## 项目结构

```
llm-finetune/
├── data/                           # 训练数据
│   ├── dataset_info.json           # 数据集配置
│   └── identity_train.json         # 身份认知数据
├── output/                         # 模型输出
│   ├── qwen3_vl_8b_identity/       # LoRA 适配器权重
│   ├── qwen3_vl_8b_merged/         # 合并后模型
│   └── qwen3_vl_8b_gguf/           # GGUF 量化模型
├── finetune/                       # 微调脚本
│   ├── train.sh                    # 训练启动脚本
│   ├── merge_model.sh              # LoRA 权重合并脚本
│   ├── quantize_gguf.sh            # GGUF 静态量化脚本
│   ├── quantize_gguf_imatrix.sh    # GGUF 高精度量化脚本 (imatrix)
│   ├── quantize_bnb.py             # BitsAndBytes 量化脚本
│   ├── qwen3_vl_8b_identity.yaml   # 训练配置文件
│   ├── llama_server.sh             # llama.cpp 服务脚本
│   └── chat_identity.sh            # 对话测试脚本
├── evaluation/                     # 评测脚本
│   ├── run_full_eval.py            # ⭐ 评测总入口脚本
│   ├── eval_mmlu.py                # MMLU 评测 (EvalScope)
│   └── evalkit_run_api.json        # VLMEvalKit 配置
├── docs/                           # 文档
│   └── quantization_methods.md     # 量化方法详解
├── third-party/
│   ├── VLMEvalKit/                 # 多模态评测工具
│   └── evalscope/                  # 纯文本评测工具
├── requirements.txt                # Python 依赖
└── README.md
```

## 环境准备

### 1. 创建 Conda 环境

```bash
conda create -n llama_factory python=3.11 -y
conda activate llama_factory
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 安装 Flash Attention (可选，加速训练)

```bash
pip install flash-attn --no-build-isolation
```

### 4. 验证安装

```bash
llamafactory-cli version
python -c "import vllm; print(vllm.__version__)"
```

## 微调流程

### Step 1: 模型训练

```bash
./finetune/train.sh
```

训练配置文件: `finetune/qwen3_vl_8b_identity.yaml`

关键参数说明:
| 参数 | 值 | 说明 |
|------|-----|------|
| `lora_rank` | 64 | LoRA 秩 |
| `lora_alpha` | 128 | LoRA 缩放因子 |
| `num_train_epochs` | 30 | 训练轮数 |
| `learning_rate` | 5e-5 | 学习率 |

### Step 2: 权重合并

```bash
./finetune/merge_model.sh
```

将 Base 模型与 LoRA 适配器合并为完整模型。

### Step 3: 模型量化 (可选)

提供多种量化方案，详细对比见 [docs/quantization_methods.md](docs/quantization_methods.md)。

#### GGUF 静态量化 (Q4_K_M，推荐)

```bash
./finetune/quantize_gguf.sh
```

快速量化，无需校准数据，适用于 llama.cpp / Ollama 部署。

#### GGUF 高精度量化 (imatrix)

```bash
./finetune/quantize_gguf_imatrix.sh
```

使用重要性矩阵的高精度量化，精度损失更小，但需要更长时间。

#### BitsAndBytes 量化 (NF4)

```bash
python finetune/quantize_bnb.py \
    --input_model /path/to/model \
    --output_dir ./output/model_bnb
```

适用于 transformers 生态，对 VLM 支持好。

| 量化方法 | 输出格式 | 精度损失 | 校准数据 | 推荐场景 |
|---------|---------|---------|---------|---------|
| Q4_K_M | GGUF | ~4-6% | 不需要 | llama.cpp 快速部署 |
| imatrix | GGUF | ~2-4% | 需要 | llama.cpp 高精度 |
| BitsAndBytes | HF | ~2-4% | 不需要 | transformers/VLM |

## 模型评测

### 评测架构

```
┌─────────────────────────────────────────────────┐
│          evaluation/run_full_eval.py            │
│              (评测总入口脚本)                    │
│                                                 │
│  自动启动服务 → 运行评测 → 生成对比报告         │
└─────────────────────────────────────────────────┘
                    │
     ┌──────────────┴──────────────┐
     ▼                             ▼
┌─────────────┐              ┌─────────────┐
│ MMLU 评测   │              │ MMBench评测 │
│ (EvalScope) │              │(VLMEvalKit) │
│  纯文本     │              │  多模态     │
└─────────────┘              └─────────────┘
```

### 支持的模型

| 模型 | 说明 | 服务类型 |
|------|------|----------|
| `base` | 原始 Qwen3-VL-8B-Instruct | vLLM |
| `merged` | 微调后合并权重的模型 | vLLM |
| `gguf` | INT4 量化后的模型 | llama.cpp |

### 快速开始

```bash
# 评测所有模型 (base + merged + gguf)
python evaluation/run_full_eval.py

# 快速评测 (限制100样本)
python evaluation/run_full_eval.py --quick

# 评测单个模型
python evaluation/run_full_eval.py --models base
python evaluation/run_full_eval.py --models merged
python evaluation/run_full_eval.py --models gguf

# 仅运行某个 benchmark
python evaluation/run_full_eval.py --benchmarks mmlu
python evaluation/run_full_eval.py --benchmarks mmbench

# 组合使用
python evaluation/run_full_eval.py --models base merged --benchmarks mmlu --quick
```

### 评测结果

评测完成后，结果保存在 `evaluation/eval_results/full_eval_<timestamp>/`:

```
full_eval_20260118_120000/
├── evaluation_report.md      # Markdown 格式报告
├── evaluation_results.json   # JSON 格式结果
├── qwen3_vl_8b_base/
│   ├── mmlu/                 # MMLU 评测结果
│   └── mmbench/              # MMBench 评测结果
├── qwen3_vl_8b_merged/
│   └── ...
└── qwen3_vl_8b_gguf/
    └── ...
```

### 单独运行评测

#### MMLU 评测 (需要先启动 API 服务)

```bash
# 1. 启动 vLLM 服务
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/model \
    --port 8100 \
    --trust-remote-code

# 2. 运行评测
python evaluation/eval_mmlu.py \
    --api_url http://localhost:8100/v1 \
    --api_model qwen3-vl \
    --no_cot \
    --batch_size 32
```

#### MMBench 评测 (VLMEvalKit)

```bash
# 1. 启动 API 服务 (同上)

# 2. 运行 VLMEvalKit
python third-party/VLMEvalKit/run.py \
    --config evaluation/evalkit_run_api.json \
    --work-dir ./evaluation/eval_results/mmbench
```

## 启动模型服务

### vLLM 服务 (HuggingFace 模型)

```bash
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/model \
    --port 8100 \
    --trust-remote-code \
    --gpu-memory-utilization 0.9 \
    --max-model-len 8192
```

### llama.cpp 服务 (GGUF 模型)

```bash
# INT4 量化模型
./finetune/llama_server.sh

# FP16 模型
./finetune/llama_server.sh --fp16

# 启用多模态
./finetune/llama_server.sh --multimodal

# 指定端口
./finetune/llama_server.sh --port 8080
```

**多模态模型关键参数**（已在评测脚本中配置）：

```bash
llama-server \
    --model model.gguf \
    --mmproj mmproj-f16.gguf \    # 视觉编码器（保持 FP16）
    --ctx-size 32768 \
    --ubatch-size 2048 \          # 处理图像 token 需要较大 ubatch
    --parallel 4                   # 支持并发请求
```

## 数据格式

训练数据使用 Alpaca 格式:

```json
{
  "instruction": "用户指令/问题",
  "input": "可选的额外输入",
  "output": "期望的模型回复"
}
```

数据集配置在 `data/dataset_info.json` 中注册。

## 常见问题

### Q1: CUDA Out of Memory

调整 `qwen3_vl_8b_identity.yaml`:
```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
cutoff_len: 1024
```

### Q2: 模型下载慢

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### Q3: 评测服务启动超时

检查 GPU 显存是否足够，或尝试减小 `--gpu-memory-utilization` 参数。

### Q4: VLMEvalKit 评测失败

确保 VLMEvalKit 正确安装:
```bash
cd third-party/VLMEvalKit
pip install -e .
```

### Q5: llama-server 处理图像时崩溃

错误信息：`non-causal attention requires n_ubatch >= n_tokens`

解决方案：增大 `--ubatch-size` 参数（至少 2048）：
```bash
llama-server --model model.gguf --mmproj mmproj.gguf --ubatch-size 2048
```

### Q6: vLLM 服务模型 ID 不匹配

错误信息：`The model 'xxx' does not exist`

解决方案：启动 vLLM 时指定 `--served-model-name`：
```bash
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/model \
    --served-model-name my_model_name
```


## 参考资料

- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- [VLMEvalKit](https://github.com/open-compass/VLMEvalKit)
- [EvalScope](https://github.com/modelscope/evalscope)
- [vLLM](https://github.com/vllm-project/vllm)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)
