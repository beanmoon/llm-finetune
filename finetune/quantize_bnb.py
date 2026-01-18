#!/usr/bin/env python3
"""
BitsAndBytes 量化脚本

使用 bitsandbytes 进行 4-bit/8-bit 量化，对视觉语言模型支持较好。
不需要校准数据，量化速度快。

特点:
- 对 VLM（如 Qwen3-VL）支持好
- 只量化 LLM 部分，视觉编码器保持 fp16
- 不需要校准数据
- 量化后的模型可直接用 transformers 加载

使用方法:
    python quantize_bnb.py --input_model /path/to/model --output_dir ./output/bnb
    python quantize_bnb.py --input_model /path/to/model --output_dir ./output/bnb --bits 8
"""

import argparse
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def quantize_bnb(
    input_model: str,
    output_dir: str,
    bits: int = 4,
    double_quant: bool = True,
    quant_type: str = "nf4",
):
    """使用 BitsAndBytes 进行量化"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("BitsAndBytes 量化")
    logger.info("=" * 60)
    logger.info(f"输入模型: {input_model}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"量化位数: {bits}")
    logger.info(f"双重量化: {double_quant}")
    logger.info(f"量化类型: {quant_type}")
    logger.info("=" * 60)

    # 配置量化参数
    if bits == 4:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=double_quant,
            bnb_4bit_quant_type=quant_type,  # nf4 或 fp4
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
        )

    # 加载 processor
    logger.info("加载 processor...")
    processor = AutoProcessor.from_pretrained(input_model, trust_remote_code=True)

    # 加载并量化模型
    logger.info("加载并量化模型（这可能需要几分钟）...")
    model = AutoModelForCausalLM.from_pretrained(
        input_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # 保存量化后的模型
    logger.info(f"保存量化模型到 {output_dir}...")
    model.save_pretrained(str(output_path))
    processor.save_pretrained(str(output_path))

    # 保存量化配置信息
    config_info = {
        "quantization_method": "bitsandbytes",
        "bits": bits,
        "double_quant": double_quant,
        "quant_type": quant_type,
        "source_model": input_model,
    }

    import json
    with open(output_path / "quantization_config.json", "w") as f:
        json.dump(config_info, f, indent=2)

    logger.info("=" * 60)
    logger.info("量化完成!")
    logger.info(f"量化模型: {output_dir}")
    logger.info("")
    logger.info("使用方法:")
    logger.info("  from transformers import AutoModelForCausalLM")
    logger.info(f"  model = AutoModelForCausalLM.from_pretrained('{output_dir}')")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="BitsAndBytes 量化脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input_model",
        type=str,
        default="/mnt/data/yinlutong/models/Qwen3-VL-8B-Instruct",
        help="输入模型路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output/qwen3_vl_8b_bnb",
        help="输出目录",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[4, 8],
        help="量化位数 (4 或 8)",
    )
    parser.add_argument(
        "--no_double_quant",
        action="store_true",
        help="禁用双重量化（仅 4-bit 有效）",
    )
    parser.add_argument(
        "--quant_type",
        type=str,
        default="nf4",
        choices=["nf4", "fp4"],
        help="量化类型 (nf4 通常更好)",
    )
    args = parser.parse_args()

    quantize_bnb(
        input_model=args.input_model,
        output_dir=args.output_dir,
        bits=args.bits,
        double_quant=not args.no_double_quant,
        quant_type=args.quant_type,
    )


if __name__ == "__main__":
    main()
