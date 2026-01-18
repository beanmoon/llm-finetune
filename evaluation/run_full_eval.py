#!/usr/bin/env python3
"""
模型评测总入口脚本

评测三种模型在纯文本(MMLU)和多模态(MMBench)上的性能：
- base: 原始基座模型
- merged: 微调后合并权重的模型
- gguf: 量化后的GGUF模型

使用方法:
    # 评测所有模型（默认）
    python run_full_eval.py

    # 评测单个模型
    python run_full_eval.py --models base
    python run_full_eval.py --models merged
    python run_full_eval.py --models gguf

    # 快速评测（限制样本数）
    python run_full_eval.py --quick

    # 仅评测某个benchmark
    python run_full_eval.py --benchmarks mmlu
    python run_full_eval.py --benchmarks mmbench
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent


@dataclass
class ModelConfig:
    name: str
    model_path: str
    server_type: str  # vllm 或 llama
    port: int
    extra_args: list[str] = field(default_factory=list)
    mmproj_path: str | None = None


# 模型配置
MODEL_CONFIGS = {
    "base": ModelConfig(
        name="qwen3_vl_8b_base",
        model_path="/mnt/data/yinlutong/models/Qwen3-VL-8B-Instruct",
        server_type="vllm",
        port=8100,
    ),
    "merged": ModelConfig(
        name="qwen3_vl_8b_merged",
        model_path=str(PROJECT_ROOT / "output/qwen3_vl_8b_mianbi_merged"),
        server_type="vllm",
        port=8100,
    ),
    "gguf": ModelConfig(
        name="qwen3_vl_8b_gguf",
        model_path=str(PROJECT_ROOT / "output/qwen3_vl_8b_mainbi_gguf_imatrix/qwen3-vl-8b-q4_k_m-imatrix.gguf"),
        server_type="llama",
        port=8100,
        mmproj_path=str(PROJECT_ROOT / "output/qwen3_vl_8b_mainbi_gguf_imatrix/qwen3-vl-8b-mmproj-f16.gguf"),
    ),
}

LLAMA_CPP_PATH = os.environ.get("LLAMA_CPP_PATH", "/mnt/data/yinlutong/codes/llama.cpp")
EVALKIT_CONFIG_TEMPLATE = SCRIPT_DIR / "evalkit_run_api.json"


def wait_for_server(url: str, timeout: int = 300) -> bool:
    """等待服务就绪"""
    import urllib.request
    import urllib.error

    start = time.time()
    while time.time() - start < timeout:
        try:
            req = urllib.request.Request(f"{url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionRefusedError):
            pass
        time.sleep(2)
    return False


def start_vllm_server(config: ModelConfig, log_file: Path) -> subprocess.Popen:
    """启动 vLLM 服务"""
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", config.model_path,
        "--served-model-name", config.name,
        "--trust-remote-code",
        "--port", str(config.port),
        "--gpu-memory-utilization", "0.9",
        "--max-model-len", "8192",
    ]
    logger.info(f"启动 vLLM 服务: {config.model_path}")
    logger.info(f"服务日志: {log_file}")
    log_handle = open(log_file, "w")
    return subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)


def start_llama_server(config: ModelConfig, log_file: Path) -> subprocess.Popen:
    """启动 llama.cpp 服务"""
    server_bin = Path(LLAMA_CPP_PATH) / "build/bin/llama-server"
    if not server_bin.exists():
        server_bin = Path(LLAMA_CPP_PATH) / "llama-server"

    if not server_bin.exists():
        raise FileNotFoundError(f"找不到 llama-server: {server_bin}")

    cmd = [
        str(server_bin),
        "--model", config.model_path,
        "--host", "0.0.0.0",
        "--port", str(config.port),
        "--ctx-size", "32768",
        "--ubatch-size", "2048",  # 视觉模型需要较大的 ubatch 来处理图像 token
        "--n-gpu-layers", "999",
        "--flash-attn", "on",
        "--parallel", "4",  # 支持并发请求
    ]
    if config.mmproj_path and Path(config.mmproj_path).exists():
        cmd.extend(["--mmproj", config.mmproj_path])

    logger.info(f"启动 llama.cpp 服务: {config.model_path}")
    logger.info(f"服务日志: {log_file}")
    log_handle = open(log_file, "w")
    return subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)


def stop_server(proc: subprocess.Popen):
    """停止服务"""
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def run_mmlu_eval(
    api_url: str,
    model_name: str,
    output_dir: Path,
    limit: int | None = None,
) -> dict | None:
    """运行 MMLU 评测"""
    logger.info(f"开始 MMLU 评测: {model_name}")
    cmd = [
        sys.executable, str(SCRIPT_DIR / "eval_mmlu.py"),
        "--api_url", api_url,
        "--api_model", model_name,
        "--output_dir", str(output_dir / "mmlu"),
        "--no_cot",
        "--batch_size", "16",
        "--max_tokens", "16",  # MMLU 只需输出 A/B/C/D，无需长文本
    ]
    if limit:
        cmd.extend(["--limit", str(limit)])

    # 不捕获输出，让进度实时显示在终端
    result = subprocess.run(cmd)
    if result.returncode != 0:
        logger.error(f"MMLU 评测失败 (返回码: {result.returncode})")
        return None

    try:
        report_files = list((output_dir / "mmlu").rglob("*/reports/*/mmlu.json"))
        if report_files:
            with open(report_files[-1]) as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"读取 MMLU 结果失败: {e}")
    return None


def run_mmbench_eval(
    api_url: str,
    model_name: str,
    output_dir: Path,
    limit: int | None = None,
) -> dict | None:
    """运行 MMBench 评测（使用 VLMEvalKit）"""
    logger.info(f"开始 MMBench 评测: {model_name}")

    # 读取配置模板并注入实际值
    with open(EVALKIT_CONFIG_TEMPLATE) as f:
        config_text = f.read()

    config_text = config_text.replace("__MODEL_NAME__", model_name)
    config_text = config_text.replace("__API_BASE__", f"{api_url}/chat/completions")
    config = json.loads(config_text)

    if limit:
        config["data"]["MMBench_DEV_EN_V11"]["limit"] = limit

    output_dir.mkdir(parents=True, exist_ok=True)
    config_file = output_dir / "mmbench_config.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    vlmeval_run = PROJECT_ROOT / "third-party/VLMEvalKit/run.py"
    cmd = [
        sys.executable, str(vlmeval_run),
        "--config", str(config_file),
        "--work-dir", str(output_dir / "mmbench"),
        "--reuse",
        "--api-nproc", "16",
    ]

    # 不捕获输出，让进度实时显示在终端
    result = subprocess.run(cmd)
    if result.returncode != 0:
        logger.error(f"MMBench 评测失败 (返回码: {result.returncode})")
        return None

    try:
        result_files = list((output_dir / "mmbench").rglob(f"*{model_name}*.json"))
        if result_files:
            with open(result_files[-1]) as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"读取 MMBench 结果失败: {e}")
    return None


def evaluate_model(
    model_key: str,
    benchmarks: list[str],
    output_dir: Path,
    limit: int | None = None,
) -> dict:
    """评测单个模型"""
    config = MODEL_CONFIGS[model_key]
    logger.info("=" * 60)
    logger.info(f"开始评测模型: {config.name}")
    logger.info(f"模型路径: {config.model_path}")
    logger.info(f"服务类型: {config.server_type}")
    logger.info("=" * 60)

    if not Path(config.model_path).exists():
        logger.error(f"模型文件不存在: {config.model_path}")
        return {"model": config.name, "error": "模型文件不存在"}

    model_output_dir = output_dir / config.name
    model_output_dir.mkdir(parents=True, exist_ok=True)
    server_log = model_output_dir / "server.log"

    if config.server_type == "vllm":
        proc = start_vllm_server(config, server_log)
    else:
        proc = start_llama_server(config, server_log)

    results = {"model": config.name, "benchmarks": {}}
    api_url = f"http://localhost:{config.port}/v1"

    try:
        logger.info("等待服务启动...")
        if not wait_for_server(f"http://localhost:{config.port}"):
            logger.error("服务启动超时")
            return {"model": config.name, "error": "服务启动超时"}
        logger.info("服务已就绪")

        if "mmlu" in benchmarks:
            mmlu_result = run_mmlu_eval(api_url, config.name, model_output_dir, limit)
            if mmlu_result:
                results["benchmarks"]["mmlu"] = mmlu_result

        if "mmbench" in benchmarks:
            mmbench_result = run_mmbench_eval(api_url, config.name, model_output_dir, limit)
            if mmbench_result:
                results["benchmarks"]["mmbench"] = mmbench_result

    finally:
        logger.info(f"停止服务: {config.name}")
        stop_server(proc)
        time.sleep(5)

    return results


def generate_report(all_results: list[dict], output_dir: Path):
    """生成对比报告"""
    logger.info("生成评测报告...")

    report_lines = [
        "# 模型评测报告",
        f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        "## 评测结果汇总\n",
        "| 模型 | MMLU (Acc) | MMBench (Acc) |",
        "|------|------------|---------------|",
    ]

    for result in all_results:
        model = result.get("model", "N/A")
        mmlu_acc = "N/A"
        mmbench_acc = "N/A"

        benchmarks = result.get("benchmarks", {})
        if "mmlu" in benchmarks:
            mmlu_data = benchmarks["mmlu"]
            if isinstance(mmlu_data, dict):
                mmlu_acc = f"{mmlu_data.get('accuracy', mmlu_data.get('weighted avg', {}).get('accuracy', 'N/A'))}"
        if "mmbench" in benchmarks:
            mmbench_data = benchmarks["mmbench"]
            if isinstance(mmbench_data, dict):
                mmbench_acc = f"{mmbench_data.get('Overall', mmbench_data.get('overall', 'N/A'))}"

        report_lines.append(f"| {model} | {mmlu_acc} | {mmbench_acc} |")

    report_lines.extend([
        "\n## 详细结果\n",
        "详细结果保存在各模型的子目录中。",
    ])

    report_path = output_dir / "evaluation_report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))

    # 保存 JSON 结果
    json_path = output_dir / "evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    logger.info(f"报告已保存: {report_path}")
    logger.info(f"JSON 结果: {json_path}")


def main():
    parser = argparse.ArgumentParser(
        description="模型评测总入口脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["base", "merged", "gguf"],
        default=["base", "merged", "gguf"],
        help="要评测的模型列表",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=["mmlu", "mmbench"],
        default=["mmlu", "mmbench"],
        help="要运行的评测任务",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_DIR / "eval_results"),
        help="结果输出目录",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="快速评测（每个任务限制100样本）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="样本数量限制",
    )
    args = parser.parse_args()

    limit = args.limit or (100 if args.quick else None)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"full_eval_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("模型评测总入口")
    logger.info("=" * 60)
    logger.info(f"评测模型: {args.models}")
    logger.info(f"评测任务: {args.benchmarks}")
    logger.info(f"样本限制: {limit or '无限制'}")
    logger.info(f"输出目录: {output_dir}")
    logger.info("=" * 60)

    all_results = []
    for model_key in args.models:
        result = evaluate_model(model_key, args.benchmarks, output_dir, limit)
        all_results.append(result)

    generate_report(all_results, output_dir)

    logger.info("=" * 60)
    logger.info("全部评测完成！")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
