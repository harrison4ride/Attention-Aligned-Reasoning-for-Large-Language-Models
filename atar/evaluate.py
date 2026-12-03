"""Score result files and print the main table.

    python -m atar.evaluate results/Qwen3-4B-Instruct-2507 results/Llama-3.1-8B-Instruct

Each argument is a result directory written by ``atar.run`` (one directory per
model). Completions are scored again with the current deterministic scorers, so
a scorer fix never requires new generations. Shards of one task are merged. BBH
is the micro-average over its six subtasks, as in the paper.

``--judge`` additionally asks an LLM whether each completion matches the gold
answer, which is the protocol the paper used for AQuA, MATH, T4D and BBH. It
needs an OpenAI-compatible endpoint: set ``OPENAI_API_KEY`` and, if required,
``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from .paper_results import COLUMNS, PAPER_ATAR
from .tasks import TASKS, Example

HEADERS = {"gsm8k": "GSM8K", "aqua": "AQuA", "math500": "MATH-500", "strategyqa": "StrategyQA", "t4d": "T4D", "bbh": "BBH"}

JUDGE_PROMPT = (
    "You are an objective evaluator. Your task is to compare a Model's Prediction against the Correct Answer "
    "and determine if they match.\n\nQuestion: {question}\n\nGround Truth (Final Answer): {gold}\n\n"
    'Model Prediction: "{completion}"\n\nEvaluation Criteria:\n'
    "Compare the Model Prediction strictly against the Ground Truth (Final Answer).\n"
    'Disregard minor formatting differences (e.g., "50%" vs "0.5") if the semantic value is identical.\n'
    "If the model specifies the correct option letter or states the correct content, output \"Yes\".\n"
    'If the prediction is clearly incorrect, output "No".\n'
    'If the prediction is ambiguous, incomplete, or unrelated to the question, output "Uncertain".\n'
    'Response: Output ONLY one of the following words: "Yes", "No", or "Uncertain". Do not provide explanations.'
)


def load_run(run_dir: Path) -> dict[str, list[dict]]:
    """Read every task file of a result directory; merge shards and drop duplicate ids."""
    records: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(run_dir.glob("*.jsonl")):
        task_name = path.name.split(".")[0]
        if task_name not in TASKS:
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    records[task_name][record["id"]] = record
    return {name: list(rows.values()) for name, rows in records.items()}


def rescore(records: dict[str, list[dict]]) -> None:
    """Replace the stored prediction and correctness with the current scorer's."""
    for task_name, rows in records.items():
        task = TASKS[task_name]
        examples = {example.id: example for example in task.load()}
        for row in rows:
            example = examples.get(row["id"]) or Example(row["id"], row["question"], row["gold"])
            row["prediction"], row["correct"] = task.score(row["completion"], example)


def judge(records: dict[str, list[dict]], model: str, cache_path: Path) -> None:
    """Add ``judge_correct`` to every record; answers are cached on disk."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ.get("OPENAI_BASE_URL"))
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for rows in records.values():
        for row in rows:
            if row["id"] not in cache:
                prompt = JUDGE_PROMPT.format(question=row["question"], gold=row["gold"], completion=row["completion"])
                reply = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
                cache[row["id"]] = (reply.choices[0].message.content or "").strip()
                cache_path.write_text(json.dumps(cache))
            row["judge_correct"] = cache[row["id"]].lower().startswith("yes")


def summarise(records: dict[str, list[dict]], key: str = "correct") -> dict[str, dict]:
    """Accuracy per Table-1 column."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for task_name, rows in records.items():
        groups[TASKS[task_name].group].extend(rows)
    summary = {}
    for group, rows in groups.items():
        expected = sum(len(TASKS[name].load()) for name in TASKS if TASKS[name].group == group)
        summary[group] = {
            "accuracy": 100.0 * sum(bool(row.get(key)) for row in rows) / len(rows),
            "n": len(rows),
            "expected": expected,
            "no_answer": sum(row["prediction"] is None for row in rows),
            "truncated": sum(row["finish_reason"] == "length" for row in rows),
            "forced": sum(bool(row.get("forced_final_answer")) for row in rows),
            "new_tokens": sum(row["new_tokens"] for row in rows) / len(rows),
        }
    return summary


def format_table(rows: list[tuple[str, str, dict[str, dict]]]) -> str:
    """Markdown table: the paper's ATAR row (when known) and this repository's row per model."""
    lines = [
        "| Model | Source | " + " | ".join(HEADERS[c] for c in COLUMNS) + " |",
        "| --- | --- |" + " ---: |" * len(COLUMNS),
    ]
    for model, label, summary in rows:
        paper = PAPER_ATAR.get(model)
        if paper:
            lines.append(f"| {model} | paper | " + " | ".join(f"{v:.2f}" for v in paper) + " |")
        cells = []
        for column in COLUMNS:
            entry = summary.get(column)
            if entry is None:
                cells.append("-")
                continue
            partial = "" if entry["n"] == entry["expected"] else f" (n={entry['n']})"
            cells.append(f"{entry['accuracy']:.2f}{partial}")
        lines.append(f"| {'' if paper else model} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="result directories: <out-dir>/<model>")
    parser.add_argument("--judge", default=None, metavar="MODEL", help="also score with this LLM judge")
    parser.add_argument("--details", action="store_true", help="print per-task statistics")
    parser.add_argument("--json", type=Path, default=None, help="write the summaries to this file")
    args = parser.parse_args(argv)

    rows = []
    output = {}
    for run_dir in args.runs:
        records = load_run(run_dir)
        if not records:
            print(f"no result files in {run_dir}")
            continue
        rescore(records)
        model = run_dir.resolve().name
        summary = summarise(records)
        rows.append((model, "this repository", summary))
        output[model] = summary
        if args.judge:
            judge(records, args.judge, run_dir / "judge_cache.json")
            judged = summarise(records, key="judge_correct")
            rows.append((model, "this repository (judge)", judged))
            output[f"{model}/judge"] = judged
        if args.details:
            print(f"\n{model}")
            for task_name in sorted(records):
                task_rows = records[task_name]
                accuracy = 100.0 * sum(row["correct"] for row in task_rows) / len(task_rows)
                tokens = sum(row["new_tokens"] for row in task_rows) / len(task_rows)
                print(
                    f"  {task_name:42s} n={len(task_rows):5d} acc={accuracy:6.2f} no_answer="
                    f"{sum(row['prediction'] is None for row in task_rows):4d} truncated="
                    f"{sum(row['finish_reason'] == 'length' for row in task_rows):4d} forced="
                    f"{sum(bool(row.get('forced_final_answer')) for row in task_rows):4d} tokens={tokens:6.0f}"
                )
    print()
    print(format_table(rows))
    if args.json:
        args.json.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
