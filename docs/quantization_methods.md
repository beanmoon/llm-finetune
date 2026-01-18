# 大模型量化方法详解

本文档详细介绍常见的大模型量化方法，包括原理、特点、适用场景和使用建议。

## 目录

- [1. 量化基础概念](#1-量化基础概念)
- [2. 静态量化方法](#2-静态量化方法)
- [3. 动态量化方法](#3-动态量化方法)
- [4. 混合精度方法](#4-混合精度方法)
- [5. 方法对比总结](#5-方法对比总结)
- [6. 选型指南](#6-选型指南)
- [7. 本项目支持的量化方案](#7-本项目支持的量化方案)

---

## 1. 量化基础概念

### 1.1 什么是量化？

量化是将模型权重从高精度（如 FP32/FP16）转换为低精度（如 INT8/INT4）的过程，目的是：

- **减少模型体积**：4-bit 量化可将模型大小压缩至原来的 1/4
- **降低显存占用**：使大模型能在消费级 GPU 上运行
- **提升推理速度**：低精度计算通常更快

### 1.2 量化分类

| 分类方式 | 类型 | 说明 |
|---------|------|------|
| **按校准数据** | 静态量化 | 不需要校准数据，直接根据权重分布量化 |
|  | 动态量化 | 需要校准数据，根据激活值分布优化量化 |
| **按量化时机** | 训练后量化 (PTQ) | 模型训练完成后进行量化 |
|  | 量化感知训练 (QAT) | 训练过程中模拟量化 |
| **按量化粒度** | 逐层量化 | 每层使用相同的量化参数 |
|  | 逐通道量化 | 每个通道使用不同的量化参数 |
|  | 分组量化 | 按 group_size 分组，每组使用不同参数 |

### 1.3 常见数据类型

| 类型 | 位数 | 范围 | 说明 |
|------|------|------|------|
| FP32 | 32-bit | 很大 | 训练标准精度 |
| FP16 | 16-bit | ±65504 | 推理常用精度 |
| BF16 | 16-bit | 与 FP32 相同 | 训练推理兼顾 |
| FP8 | 8-bit | 有限 | H100 等新 GPU 支持 |
| INT8 | 8-bit | -128~127 | 整数量化 |
| INT4 | 4-bit | -8~7 | 极低精度量化 |
| NF4 | 4-bit | 非均匀分布 | BitsAndBytes 专用 |

---

## 2. 静态量化方法

静态量化**不需要校准数据**，直接根据权重的统计特性进行量化，速度快但精度损失相对较大。

### 2.1 llama.cpp K-Quant

llama.cpp 提供的量化方法，是目前 GGUF 格式的标准量化方案。

#### 原理

- 将权重分块，每块使用独立的缩放因子
- 不同层可以使用不同的量化精度（混合精度）
- K-Quant 系列使用更复杂的量化策略，精度更高

#### 常用量化类型

| 类型 | 位数 | 模型大小 (7B) | 精度损失 | 推荐场景 |
|------|------|-------------|---------|---------|
| Q2_K | 2.5-bit | ~2.8 GB | 大 (~15%) | 极限压缩 |
| Q3_K_S | 3.0-bit | ~3.0 GB | 较大 (~10%) | 低端设备 |
| Q3_K_M | 3.5-bit | ~3.3 GB | 中等 (~8%) | 平衡 |
| Q4_0 | 4.0-bit | ~3.8 GB | 中等 (~6%) | 基础 4-bit |
| **Q4_K_M** | 4.5-bit | ~4.0 GB | 较小 (~4%) | **推荐** |
| Q4_K_S | 4.5-bit | ~3.9 GB | 较小 (~5%) | 略小体积 |
| Q5_K_M | 5.5-bit | ~4.8 GB | 小 (~2%) | 追求精度 |
| Q6_K | 6.5-bit | ~5.5 GB | 很小 (~1%) | 高精度 |
| Q8_0 | 8.0-bit | ~7.2 GB | 极小 (<1%) | 最高精度 |

#### 优缺点

**优点：**
- 不需要校准数据，量化速度快（几分钟）
- 支持 CPU 和 GPU 推理
- 生态完善（Ollama、LM Studio 等都支持）
- 支持多模态模型（Qwen-VL、LLaVA 等）

**缺点：**
- 精度损失比动态量化大
- 推理速度不如专门优化的引擎

#### 使用方法

```bash
# 本项目提供的脚本
./finetune/quantize_gguf.sh

# 或手动使用 llama.cpp
llama-quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M
```

### 2.2 BitsAndBytes

HuggingFace 生态的量化方案，与 transformers 深度集成。

#### 原理

- **NF4 (4-bit NormalFloat)**：假设权重服从正态分布，使用非均匀量化
- **Double Quantization**：对量化参数再次量化，进一步节省空间
- **INT8**：标准 8-bit 整数量化

#### 配置示例

```python
from transformers import BitsAndBytesConfig

# 4-bit NF4 量化（推荐）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,  # 双重量化
    bnb_4bit_quant_type="nf4",       # NF4 类型
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# 8-bit 量化
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
)
```

#### 优缺点

**优点：**
- 不需要校准数据
- 与 transformers 深度集成，使用简单
- 支持 VLM（视觉语言模型）
- 可用于 QLoRA 微调

**缺点：**
- 推理速度不如 GPTQ/AWQ 优化好
- 只能在 HuggingFace 生态中使用
- 不能导出为 GGUF 格式

#### 使用方法

```bash
# 本项目提供的脚本
python finetune/quantize_bnb.py \
    --input_model /path/to/model \
    --output_dir ./output/model_bnb
```

---

## 3. 动态量化方法

动态量化**需要校准数据**，通过分析模型在真实数据上的行为来优化量化策略，精度损失更小。

### 3.1 GPTQ (GPT Quantization)

#### 原理

GPTQ 使用二阶信息（Hessian 矩阵）来最小化量化误差：

1. 逐层处理，每次量化一层的权重
2. 计算 Hessian 矩阵来评估每个权重的重要性
3. 按重要性顺序量化，同时调整其他权重来补偿误差
4. 使用校准数据计算激活值，指导量化过程

#### 关键参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| bits | 量化位数 | 4 |
| group_size | 分组大小 | 128 |
| desc_act | 按激活值降序处理 | True |
| damp_percent | 阻尼系数 | 0.01 |

#### 优缺点

**优点：**
- 4-bit 量化精度接近原始模型（损失 ~1-3%）
- 生态成熟，vLLM/transformers 都支持
- 推理速度经过优化

**缺点：**
- 量化耗时长（几小时）
- 需要准备校准数据
- 对 VLM 支持有限

#### 使用示例

```python
from transformers import AutoModelForCausalLM, GPTQConfig

gptq_config = GPTQConfig(
    bits=4,
    group_size=128,
    desc_act=True,
    dataset="c4",  # 校准数据集
)

model = AutoModelForCausalLM.from_pretrained(
    "model_path",
    quantization_config=gptq_config,
    device_map="auto",
)
```

### 3.2 AWQ (Activation-aware Weight Quantization)

#### 原理

AWQ 的核心思想是**保护重要权重**：

1. 分析校准数据上的激活值分布
2. 识别对输出影响大的权重通道
3. 对重要权重使用更高精度或特殊处理
4. 通过缩放因子优化量化效果

#### 与 GPTQ 的区别

| 对比项 | GPTQ | AWQ |
|--------|------|-----|
| 优化目标 | 最小化量化误差 | 保护重要权重 |
| 量化速度 | 慢 | 较快 |
| 精度 | 高 | 略高 |
| 复杂度 | 高（Hessian） | 中等 |

#### 优缺点

**优点：**
- 量化速度比 GPTQ 快
- 精度与 GPTQ 相当甚至更好
- 推理速度优化好

**缺点：**
- 需要校准数据
- 对 VLM 支持有限
- 与新版 transformers 可能有兼容性问题

### 3.3 SmoothQuant

#### 原理

SmoothQuant 通过**平滑激活值**来降低量化难度：

1. 观察到激活值比权重更难量化（有离群值）
2. 将激活值的量化难度转移到权重
3. 使用数学等价变换：`Y = (X / s) @ (s * W)`
4. 平滑后的激活值更容易量化

#### 适用场景

- 主要用于 INT8 量化
- 适合在 TensorRT-LLM 等推理引擎中使用
- 可与其他方法结合使用

### 3.4 GGUF-imatrix

#### 原理

llama.cpp 的改进量化方法，使用**重要性矩阵 (importance matrix)**：

1. 在校准数据上运行模型
2. 记录每个权重对输出的贡献度
3. 量化时根据重要性调整精度分配

#### 使用方法

```bash
# 1. 生成重要性矩阵
llama-imatrix -m model-f16.gguf -f calibration.txt -o imatrix.dat

# 2. 使用重要性矩阵进行量化
llama-quantize --imatrix imatrix.dat model-f16.gguf model-q4_k_m.gguf Q4_K_M
```

#### 优缺点

**优点：**
- 比普通 K-Quant 精度更高
- 输出仍是 GGUF 格式
- 可用于 llama.cpp 生态

**缺点：**
- 需要准备校准数据
- 量化时间更长

---

## 4. 混合精度方法

### 4.1 QLoRA

#### 原理

QLoRA 结合了量化和 LoRA：

1. 基座模型使用 4-bit 量化（NF4）
2. LoRA 适配器使用 FP16/BF16
3. 只训练 LoRA 参数，基座模型冻结

#### 优势

- 大幅降低微调显存需求
- 微调质量接近全参数微调
- 推理时可合并 LoRA 到基座模型

#### 显存对比 (7B 模型)

| 方法 | 显存需求 |
|------|---------|
| 全参数微调 (FP16) | ~28 GB |
| LoRA (FP16) | ~16 GB |
| QLoRA (4-bit) | ~6 GB |

### 4.2 FP8 量化

#### 原理

FP8 是一种 8-bit 浮点数格式，在 H100/H200 等新 GPU 上有硬件支持：

- **E4M3**：4 位指数 + 3 位尾数，范围大
- **E5M2**：5 位指数 + 2 位尾数，精度高

#### 优势

- 硬件原生支持，推理速度快
- 精度损失极小（<1%）
- 无需校准数据

#### 限制

- 需要 Hopper 架构 GPU (H100/H200)
- 目前支持的推理框架有限

---

## 5. 方法对比总结

### 5.1 精度对比

| 方法 | 位数 | 典型精度损失 | 备注 |
|------|------|-------------|------|
| FP16 | 16-bit | 基准 | - |
| INT8 (BNB) | 8-bit | <1% | - |
| Q8_0 (GGUF) | 8-bit | <1% | - |
| GPTQ | 4-bit | 1-3% | 需要校准 |
| AWQ | 4-bit | 1-2% | 需要校准 |
| NF4 (BNB) | 4-bit | 2-4% | 不需要校准 |
| Q4_K_M (GGUF) | 4-bit | 4-6% | 不需要校准 |
| Q2_K (GGUF) | 2-bit | 10-20% | 极限压缩 |

### 5.2 速度对比

| 方法 | 量化速度 | 推理速度 |
|------|---------|---------|
| GGUF K-Quant | 快 (几分钟) | 中等 |
| BitsAndBytes | 快 (加载时) | 较慢 |
| GPTQ | 慢 (几小时) | 快 |
| AWQ | 中等 (1-2小时) | 快 |

### 5.3 生态支持

| 方法 | transformers | vLLM | llama.cpp | Ollama |
|------|-------------|------|-----------|--------|
| BitsAndBytes | ✅ | ❌ | ❌ | ❌ |
| GPTQ | ✅ | ✅ | ❌ | ❌ |
| AWQ | ✅ | ✅ | ❌ | ❌ |
| GGUF | ❌ | ❌ | ✅ | ✅ |

---

## 6. 选型指南

### 6.1 决策流程图

```
开始
  │
  ├─ 需要什么部署格式？
  │   │
  │   ├─ GGUF (llama.cpp/Ollama)
  │   │   │
  │   │   ├─ 追求高精度？ ─── 是 ──→ GGUF-imatrix 或 Q5_K_M
  │   │   │
  │   │   └─ 快速量化？ ──── 是 ──→ Q4_K_M (推荐)
  │   │
  │   ├─ HuggingFace (transformers)
  │   │   │
  │   │   ├─ 是 VLM？ ────── 是 ──→ BitsAndBytes NF4
  │   │   │
  │   │   ├─ 追求高精度？ ─── 是 ──→ GPTQ
  │   │   │
  │   │   └─ 需要微调？ ──── 是 ──→ QLoRA (BitsAndBytes)
  │   │
  │   └─ vLLM 部署
  │       │
  │       ├─ 是 VLM？ ────── 是 ──→ 原始模型或 BitsAndBytes
  │       │
  │       └─ 纯语言模型？ ── 是 ──→ GPTQ 或 AWQ
  │
  └─ 硬件限制？
      │
      ├─ 显存 < 8GB ─────────────→ Q4_K_M (GGUF)
      ├─ 显存 8-16GB ────────────→ Q4_K_M 或 NF4
      └─ 显存 > 16GB ────────────→ 可考虑更高精度
```

### 6.2 场景推荐

| 场景 | 推荐方法 | 原因 |
|------|---------|------|
| 本地部署 (Ollama) | Q4_K_M | GGUF 格式，生态完善 |
| 服务端部署 (vLLM) | GPTQ | 高精度，推理速度快 |
| VLM 量化 | BitsAndBytes NF4 | 对 VLM 支持好 |
| 低显存微调 | QLoRA | 显存需求低 |
| 追求极致精度 | Q8_0 或 INT8 | 精度损失最小 |
| 追求极致压缩 | Q2_K | 体积最小 |
| 边缘设备 | Q4_K_S | 体积和精度平衡 |

---

## 7. 本项目支持的量化方案

### 7.1 可用脚本

| 脚本 | 方法 | 输出格式 | 状态 |
|------|------|---------|------|
| `quantize_gguf.sh` | llama.cpp K-Quant | GGUF | ✅ 可用 |
| `quantize_bnb.py` | BitsAndBytes NF4 | HuggingFace | ✅ 可用 |
| `quantize_awq.py` | AWQ | HuggingFace | ❌ 已弃用 |

### 7.2 使用示例

#### GGUF 量化 (推荐用于 llama.cpp/Ollama)

```bash
cd finetune
./quantize_gguf.sh
```

默认配置：
- 输入：`/mnt/data/yinlutong/models/Qwen3-VL-8B-Instruct`
- 输出：`output/qwen3_vl_8b_gguf/`
- 量化类型：Q4_K_M

#### BitsAndBytes 量化 (推荐用于 transformers/VLM)

```bash
cd finetune
python quantize_bnb.py \
    --input_model /path/to/model \
    --output_dir ../output/model_bnb \
    --bits 4 \
    --quant_type nf4
```

### 7.3 量化后模型使用

#### GGUF 模型

```bash
# llama.cpp
llama-cli -m output/qwen3_vl_8b_gguf/qwen3-vl-8b-q4_k_m.gguf -p "你好"

# Ollama
ollama create qwen3-vl -f Modelfile
ollama run qwen3-vl
```

#### BitsAndBytes 模型

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "output/qwen3_vl_8b_bnb",
    device_map="auto",
)
```

---

## 参考资料

- [llama.cpp Quantization](https://github.com/ggerganov/llama.cpp/blob/master/examples/quantize/README.md)
- [BitsAndBytes Documentation](https://huggingface.co/docs/bitsandbytes)
- [GPTQ Paper](https://arxiv.org/abs/2210.17323)
- [AWQ Paper](https://arxiv.org/abs/2306.00978)
- [SmoothQuant Paper](https://arxiv.org/abs/2211.10438)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
