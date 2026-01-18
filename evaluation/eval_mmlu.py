#!/usr/bin/env python3
"""
MMLU 评测脚本 (基于 EvalScope)

通过 OpenAI 兼容 API 评测模型在 MMLU 数据集上的表现。

使用方法:
    python eval_mmlu.py --api_url http://localhost:8000/v1 --api_model qwen3-vl
    python eval_mmlu.py --api_url http://localhost:8000/v1 --api_model qwen3-vl --limit 100
"""

import argparse
from datetime import datetime
from pathlib import Path

RESULTS_DIR = "./eval_results/mmlu"


def eval_mmlu_api(
    api_url: str,
    api_model: str,
    output_dir: str,
    limit: int | None = None,
    api_key: str = "EMPTY",
    dataset: str = "mmlu",
    num_fewshot: int = 5,
    batch_size: int = 1,
    max_tokens: int = 64,
    no_cot: bool = False,
) -> dict:
    """使用 EvalScope API 模式评测 MMLU"""
    from evalscope.config import TaskConfig
    from evalscope.constants import EvalType
    from evalscope.run import run_task
    from evalscope.utils.multi_choices import MultipleChoiceTemplate

    print("\n" + "=" * 60)
    print("📊 MMLU 评测 (EvalScope API 模式)")
    print("=" * 60)
    print(f"[API] 服务地址: {api_url}")
    print(f"[API] 模型名称: {api_model}")
    print(f"[EvalScope] 数据集: {dataset}")
    print(f"[EvalScope] Few-shot: {num_fewshot}")
    print(f"[EvalScope] Batch size: {batch_size}")
    print(f"[EvalScope] Max tokens: {max_tokens}")
    print(f"[EvalScope] COT: {'禁用' if no_cot else '启用'}")
    if limit:
        print(f"[EvalScope] 样本限制: {limit}")
    print("=" * 60 + "\n")

    dataset_args = {"few_shot_num": num_fewshot}
    if no_cot:
        dataset_args["prompt_template"] = MultipleChoiceTemplate.SINGLE_ANSWER

    task_cfg = TaskConfig(
        model=api_model,
        datasets=[dataset],
        dataset_args={dataset: dataset_args},
        limit=limit,
        work_dir=output_dir,
        eval_type=EvalType.SERVICE,
        api_url=api_url,
        api_key=api_key,
        eval_batch_size=batch_size,
        generation_config={"max_tokens": max_tokens, "temperature": 0.0},
    )

    results = run_task(task_cfg=task_cfg)

    return {
        "status": "completed",
        "benchmark": "MMLU",
        "method": "EvalScope-API",
        "api_url": api_url,
        "api_model": api_model,
        "results": results,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="MMLU 评测脚本 (基于 EvalScope)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 默认模式（带 COT 思考过程）
    python eval_mmlu.py --api_url http://localhost:8000/v1 --api_model qwen3-vl

    # 加速模式：禁用 COT + 大 batch + 小 max_tokens
    python eval_mmlu.py --api_url http://localhost:8100/v1 --api_model qwen3-vl --no_cot --batch_size 16 --max_tokens 16
        """,
    )

    parser.add_argument(
        "--api_url",
        type=str,
        required=True,
        help="API 服务地址 (如 http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--api_model",
        type=str,
        default="qwen3-vl",
        help="API 模型名称",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="EMPTY",
        help="API 密钥",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="mmlu",
        help="数据集名称 (mmlu, mmlu_pro, mmlu_redux)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="限制样本数",
    )
    parser.add_argument(
        "--num_fewshot",
        type=int,
        default=5,
        help="Few-shot 示例数量",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=RESULTS_DIR,
        help="结果输出目录",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="评测批处理大小 (默认 64，增大可加速)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=1024,
        help="最大生成 token 数 (MMLU 只需输出选项，1024 足够)",
    )
    parser.add_argument(
        "--no_cot",
        action="store_true",
        help="禁用 Chain-of-Thought，让模型只输出答案不输出思考过程",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"mmlu_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("🔬 MMLU 评测工具 (EvalScope)")
    print("=" * 60)
    print(f"数据集: {args.dataset}")
    print(f"Few-shot: {args.num_fewshot}")
    print(f"Batch size: {args.batch_size}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"COT: {'禁用' if args.no_cot else '启用'}")
    print(f"样本数量: {args.limit or '全部'}")
    print(f"输出目录: {output_dir}")
    print("=" * 60)

    results = eval_mmlu_api(
        api_url=args.api_url,
        api_model=args.api_model,
        output_dir=str(output_dir),
        limit=args.limit,
        api_key=args.api_key,
        dataset=args.dataset,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        no_cot=args.no_cot,
    )

    if results.get("status") == "completed":
        print("\n" + "=" * 60)
        print("✅ 评测完成!")
        print(f"📁 结果目录: {output_dir}")
        print("=" * 60)


if __name__ == "__main__":
    main()
