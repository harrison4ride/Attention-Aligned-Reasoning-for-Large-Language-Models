"""ATAR's results in Table 1 of the paper (accuracy in %, NF4 4-bit inference, LLM-judged)."""

COLUMNS = ("gsm8k", "aqua", "math500", "strategyqa", "t4d", "bbh")

# model tag -> accuracies in the order of COLUMNS
PAPER_ATAR = {
    "Llama-3.2-3B-Instruct": (78.32, 48.43, 42.40, 67.55, 43.79, 50.48),
    "Phi-4-mini-instruct": (88.02, 68.50, 62.60, 68.69, 49.47, 62.42),
    "Qwen3-4B-Instruct-2507": (93.56, 79.92, 88.60, 70.13, 71.56, 75.31),
    "Llama-3.1-8B-Instruct": (83.93, 55.51, 50.20, 73.54, 40.01, 58.53),
    "phi-4": (94.38, 79.13, 81.00, 77.82, 85.99, 75.31),
    "Qwen3-30B-A3B-Instruct-2507": (92.16, 83.46, 93.60, 79.65, 85.56, 74.43),
}
