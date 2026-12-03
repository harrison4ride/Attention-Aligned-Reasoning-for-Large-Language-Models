# ATAR: Attention-Aligned Reasoning

Implementation of **"Attention-Aligned Reasoning for Large Language Models"**.

A long reasoning chain buries the original question and the current sub-goal in
the context, and the model stops attending to them. ATAR asks the model to
interleave **plan steps** and **actions**, and steers attention during decoding.

## Installation

```bash
conda create -n atar python=3.10 -y
conda activate atar
pip install -r requirements.txt        # pinned versions used for the reported numbers
pip install -e .                        # optional: makes `import atar` work from anywhere
```

A GPU with 24 GB runs models up to 8B parameters in `bfloat16`. Larger models
need several GPUs (`--device-map auto` spreads the layers) or `--quantization nf4`.

## Quick Start

```python
from atar import Atar

atar = Atar.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
solution = atar.solve(
    "Mark buys 12 cars. Each car sells for $20,000. He pays 10% tax and another "
    "$1000 for registration each. How much does he pay for everything?"
)[0]

print(solution.text)      # the plan/action JSON
print(solution.answer)    # value of its "Final answer" entry
for step in solution.steps:
    print(step["plan"], step["confidence"], step["strength"])
```

`solve` accepts a list of questions and decodes them concurrently. Pass
`demonstrations=` to add few-shot examples in the plan/action format (the files
in `atar/assets/fewshot/` are examples).

## Reproducing the Main Table

```bash
# one benchmark
python -m atar.run --model Qwen/Qwen3-4B-Instruct-2507 --task gsm8k

# all six benchmarks, one shard per GPU (resumable)
scripts/run.sh Qwen/Qwen3-4B-Instruct-2507 "0 1"

# a model that needs several GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m atar.run --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --max-memory-per-gpu 17 --task all

# score and compare with Table 1 of the paper
python -m atar.evaluate results/Qwen3-4B-Instruct-2507 --details
```

Tasks: `gsm8k`, `aqua`, `math500`, `strategyqa`, `t4d`, and the six BBH subtasks
(`bbh` selects all six, `all` selects everything). The benchmark files are in
`data/`. Results go to `results/<model>/<task>.jsonl`, one record per question
with the completion, the extracted answer, and the confidence and strength of
every plan step.

## Repository Layout

```
atar/
  api.py            Atar: load a model and solve questions
  engine.py         batched decoder: lanes, continuous batching, forced final answer
  steering.py       SPA logit contrast, harmonic-mean confidence, dynamic strength
  tracker.py        streaming plan/action JSON tracker
  cache.py          shared-prefix KV cache and split attention
  prompts.py        the ATAR prompt and the question token span
  tasks.py          benchmarks: loading, answer extraction, scoring
  run.py            experiment runner (resumable, sharded)
  evaluate.py       scoring, result table, optional LLM judge
  paper_results.py  ATAR's results in Table 1 of the paper
  assets/fewshot/   few-shot demonstrations per task
data/               benchmark files
results/            ATAR's outputs for five models (one file per task)
scripts/            multi-GPU launcher
```

## License

Apache License 2.0; see [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{zhang2026attention,
  title={Attention-aligned reasoning for large language models},
  author={Zhang, Hongxiang and Tian, Yuan and Zhang, Tianyi},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2026},
  pages={25046--25064},
  year={2026}
}
```

ATAR uses Selective Prompt Anchoring as its steering backend:

```bibtex
@inproceedings{zhang2026attention,
  title={Attention-aligned reasoning for large language models},
  author={Zhang, Hongxiang and Tian, Yuan and Zhang, Tianyi},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2026},
  pages={25046--25064},
  year={2026}
}
```
