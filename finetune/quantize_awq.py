#!/usr/bin/env python3
"""
AWQ 动态量化脚本 (已弃用)

⚠️ 注意：AutoAWQ 与当前 transformers 版本不兼容，请使用 quantize_bnb.py 代替。

使用 AutoAWQ 对模型进行 4-bit 量化，需要校准数据。
AWQ 量化相比静态量化精度损失更小。

使用方法:
    python quantize_awq.py --input_model /path/to/model --output_dir ./output/awq
    python quantize_awq.py --input_model /path/to/model --output_dir ./output/awq --bits 4 --group_size 128
"""

import sys
print("⚠️ AutoAWQ 与当前 transformers 版本不兼容，请使用 quantize_bnb.py 代替")
print("运行: python quantize_bnb.py --help")
sys.exit(1)

import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def get_calibration_data(tokenizer, n_samples: int = 128, seq_len: int = 512) -> list[str]:
    """获取校准数据集"""
    from datasets import load_dataset

    logger.info(f"加载校准数据集 (n_samples={n_samples}, seq_len={seq_len})...")

    # 使用 wikitext 作为校准数据
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

    calibration_data = []
    for sample in dataset:
        text = sample["text"].strip()
        if len(text) > 100:  # 过滤太短的文本
            calibration_data.append(text)
        if len(calibration_data) >= n_samples:
            break

    logger.info(f"校准数据准备完成，共 {len(calibration_data)} 条")
    return calibration_data


def quantize_awq(
    input_model: str,
    output_dir: str,
    bits: int = 4,
    group_size: int = 128,
    n_samples: int = 128,
    seq_len: int = 512,
):
    """使用 AWQ 进行动态量化"""
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("AWQ 动态量化")
    logger.info("=" * 60)
    logger.info(f"输入模型: {input_model}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"量化位数: {bits}")
    logger.info(f"Group size: {group_size}")
    logger.info("=" * 60)

    # 加载 tokenizer
    logger.info("加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(input_model, trust_remote_code=True)

    # 获取校准数据
    calibration_data = get_calibration_data(tokenizer, n_samples, seq_len)

    # 加载模型
    logger.info("加载模型...")
    model = AutoAWQForCausalLM.from_pretrained(
        input_model,
        trust_remote_code=True,
        safetensors=True,
    )

    # 量化配置
    quant_config = {
        "zero_point": True,
        "q_group_size": group_size,
        "w_bit": bits,
        "version": "GEMM",
    }

    logger.info("开始量化（这可能需要较长时间）...")
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calibration_data)

    # 保存量化后的模型
    logger.info(f"保存量化模型到 {output_dir}...")
    model.save_quantized(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    logger.info("=" * 60)
    logger.info("量化完成!")
    logger.info(f"量化模型: {output_dir}")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="AWQ 动态量化脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input_model",
        type=str,
        default="/mnt/data/yinlutong/models/Qwen3-VL-8B-Instruct",
        help="输入模型路径 (HuggingFace 格式)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output/qwen3_vl_8b_awq",
        help="输出目录",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[4, 8],
        help="量化位数",
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=128,
        help="量化 group size (128 是常用值)",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=128,
        help="校准样本数量",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=512,
        help="校准序列长度",
    )
    args = parser.parse_args()

    quantize_awq(
        input_model=args.input_model,
        output_dir=args.output_dir,
        bits=args.bits,
        group_size=args.group_size,
        n_samples=args.n_samples,
        seq_len=args.seq_len,
    )


if __name__ == "__main__":
    main()
