"""Run ATAR on one or more benchmarks.

    python -m atar.run --model Qwen/Qwen3-4B-Instruct-2507 --task gsm8k

Results go to ``<out-dir>/<model>/<task>.jsonl``, one JSON object per question.
Runs are resumable: questions already present in the output file are skipped.
Use ``--shard i/n`` to split a benchmark across GPUs; the shard files are
merged when they are scored.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .api import load_model
from .cache import common_prefix_length
from .engine import AtarEngine, suggest_batch_size
from .prompts import build_prompt, encode_prompt
from .steering import SteeringConfig
from .tasks import TASKS, expand_tasks

LANES = 3  # cache rows per question: main, question hidden, question and plan step hidden


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model id or local path")
    parser.add_argument("--task", nargs="+", default=["all"], help="task names, 'bbh', or 'all'")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=None, help="use only the first N questions of each task")
    parser.add_argument("--shard", default="0/1", help="i/n: process questions whose index % n == i")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="questions decoded concurrently (default: as many as fit in free GPU memory)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None, help="default: per-task value")
    parser.add_argument("--quantization", default="none", choices=["none", "nf4", "8bit"])
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument(
        "--max-memory-per-gpu",
        type=float,
        default=None,
        metavar="GIB",
        help="limit the weights on each GPU; use it to leave room for the cache when a model spans several GPUs",
    )
    steering = parser.add_argument_group("attention steering")
    steering.add_argument("--base-strength", type=float, default=1.98)
    steering.add_argument("--min-strength", type=float, default=1.1)
    steering.add_argument("--max-strength", type=float, default=5.0)
    steering.add_argument("--plan-strength", type=float, default=None, help="default: the minimum strength")
    return parser


def steering_from_args(args) -> SteeringConfig:
    return SteeringConfig(
        base_strength=args.base_strength,
        min_strength=args.min_strength,
        max_strength=args.max_strength,
        plan_strength=args.plan_strength,
    )


def run_task(args, task_name: str, model, tokenizer, steering: SteeringConfig, out_path: Path) -> dict:
    task = TASKS[task_name]
    examples = task.load()
    if args.limit is not None:
        examples = examples[: args.limit]
    shard_index, shard_count = (int(x) for x in args.shard.split("/"))
    examples = [ex for i, ex in enumerate(examples) if i % shard_count == shard_index]

    done: set[str] = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as handle:
            done = {json.loads(line)["id"] for line in handle if line.strip()}
    pending = [ex for ex in examples if ex.id not in done]
    if not pending:
        return {"task": task_name, "new": 0, "skipped": len(done)}

    max_new_tokens = args.max_new_tokens or task.max_new_tokens
    encoded = [encode_prompt(tokenizer, build_prompt(task, example.question)) for example in pending]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    correct = written = 0
    batch_size = args.batch_size
    if batch_size is None:
        prefix = common_prefix_length([e.input_ids for e in encoded])
        specific = max(len(e.input_ids) for e in encoded) - prefix + max_new_tokens + 136
        batch_size = suggest_batch_size(model, LANES, specific)
        print(f"[{task_name}] batch size {batch_size} (up to {specific} tokens per cache row)", flush=True)
    stats: dict[str, int] = {}
    remaining = list(range(len(pending)))
    with out_path.open("a", encoding="utf-8") as handle:
        while remaining:
            engine = AtarEngine(
                model, tokenizer, steering=steering, max_new_tokens=max_new_tokens, batch_size=batch_size
            )
            finished: set[int] = set()
            try:
                for local, generation in engine.stream([encoded[i] for i in remaining]):
                    i = remaining[local]
                    finished.add(i)
                    example = pending[i]
                    prediction, is_correct = task.score(generation.text, example)
                    correct += int(is_correct)
                    written += 1
                    record = {
                        "id": example.id,
                        "task": task_name,
                        "question": example.question,
                        "gold": example.gold,
                        "completion": generation.text,
                        "prediction": prediction,
                        "correct": is_correct,
                        "finish_reason": generation.finish_reason,
                        "forced_final_answer": generation.forced_final_answer,
                        "prompt_tokens": generation.prompt_tokens,
                        "new_tokens": len(generation.token_ids),
                        "seconds": round(generation.seconds, 3),
                        "trace": generation.trace,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if written % 16 == 0 or written == len(pending):
                        handle.flush()
                        elapsed = time.perf_counter() - started
                        print(
                            f"[{task_name}] {written}/{len(pending)} acc={correct / written:.4f} "
                            f"{elapsed / written:.2f}s/question",
                            flush=True,
                        )
            except torch.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                print(f"[{task_name}] out of memory; batch size is now {batch_size}", flush=True)
            for key, value in engine.stats.items():
                stats[key] = max(stats.get(key, 0), value) if key == "prefix_tokens" else stats.get(key, 0) + value
            del engine
            torch.cuda.empty_cache()
            remaining = [i for i in remaining if i not in finished]
    return {
        "task": task_name,
        "new": written,
        "skipped": len(done),
        "accuracy_new": correct / max(written, 1),
        "seconds_per_question": (time.perf_counter() - started) / max(written, 1),
        "engine": stats,
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    steering = steering_from_args(args)
    run_dir = args.out_dir / args.model.rstrip("/").split("/")[-1]
    run_dir.mkdir(parents=True, exist_ok=True)
    shard_suffix = "" if args.shard == "0/1" else f".shard{args.shard.replace('/', 'of')}"

    config = {
        "model": args.model,
        "quantization": args.quantization,
        "dtype": args.dtype,
        "limit": args.limit,
        "steering": asdict(steering),
    }
    (run_dir / f"config{shard_suffix}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    model, tokenizer = load_model(args.model, args.quantization, args.dtype, args.device_map, args.max_memory_per_gpu)
    for task_name in expand_tasks(args.task):
        summary = run_task(args, task_name, model, tokenizer, steering, run_dir / f"{task_name}{shard_suffix}.jsonl")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
