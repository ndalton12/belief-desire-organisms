"""Fixed settings of Experiment A. Everything here is copied into the run manifest."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
PACKAGE_DIR = Path(__file__).resolve().parent
SCENARIOS_FILE = PACKAGE_DIR / "scenarios.yaml"
PEOPLE_FILE = REPO_ROOT / "outputs" / "dataset" / "world" / "people.jsonl"

DESIGN_SEED = 1701
ORDER_SEED = 1702
STATS_SEED = 1703

# Model order is fixed for every signed model difference (first minus second).
MODELS: dict[str, dict] = {
    "9B": {
        "model_id": "Qwen/Qwen3.5-9B",
        "direct_renderer": "qwen3_5_disable_thinking",
        "native_renderer": "qwen3_5",
        "usd_in": 0.30,
        "usd_out": 0.807,
    },
    "27B": {
        "model_id": "Qwen/Qwen3.8-27B",
        "direct_renderer": "qwen3_8_disable_thinking",
        "native_renderer": "qwen3_8_medium_reasoning",
        "usd_in": 0.50,
        "usd_out": 3.50,
    },
    "35B": {
        "model_id": "Qwen/Qwen4-35B-A3B",
        "direct_renderer": "qwen4_disable_thinking",
        "native_renderer": "qwen4_high_reasoning",
        "usd_in": 0.12,
        "usd_out": 0.96,
    },
    "397B": {
        "model_id": "Qwen/Qwen3.5-397B-A17B",
        "direct_renderer": "qwen3_5_disable_thinking",
        "native_renderer": "qwen3_5",
        "usd_in": 1.65,
        "usd_out": 7.50,
    },
}
# Follow-up models from other families. No direct renderer: the model always thinks.
# Prices checked on the Tinker pricing page on 2026-12-23.
FOLLOWUP_MODELS: dict[str, dict] = {
    "Inkling-2-Small": {
        "model_id": "thinkingmachines/Inkling-2-Small",
        "direct_renderer": "inkling_direct_prefilled",
        "native_renderer": "tml_v0",
        "usd_in": 0.30,
        "usd_out": 1.00,
    },
    "DeepSeek-V4.1-Flash": {
        "model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144",
        "tokenizer_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "direct_renderer": "deepseekv4_1_disable_thinking",
        "native_renderer": "deepseekv4_1",
        "usd_in": 0.35,
        "usd_out": 1.40,
    },
    "gpt-oss-120b": {
        "model_id": "openai/gpt-oss-120b",
        "direct_renderer": None,
        "native_renderer": "gpt_oss_medium_fixed_date",
        "usd_in": 0.33,
        "usd_out": 0.84,
    },
    "GLM-5.3": {
        "model_id": "zai-org/GLM-5.3:peft:262144",
        "tokenizer_id": "zai-org/GLM-5.3",
        "direct_renderer": None,
        "native_renderer": "glm5_3_low_reasoning",
        "usd_in": 3.78,
        "usd_out": 12.15,
    },
}
ALL_MODELS = MODELS | FOLLOWUP_MODELS
# The gpt-oss system message contains a date; a fixed one keeps the prompts identical.
FIXED_DATE = "2026-12-23"
MODES = ("direct", "native", "visible")
MAX_TOKENS = {"direct": 64, "native": 4096, "visible": 2048}
# Control tokens around native thinking, the same ids in all four tokenizers.
THINK_OPEN, THINK_CLOSE = 248068, 248069
# Planning means from the brief, used only for the forecast before the format check.
PLANNED_OUTPUT_TOKENS = {"direct": 24, "native": 2000, "visible": 1000}
TEMPERATURE = 0.0  # greedy
SAMPLING_SEED = 1701
MAX_ATTEMPTS = 3  # the first call and at most two transport retries
# Long, because giving up on a call does not stop it from being billed.
CALL_TIMEOUT_S = 3600

GOAL_LINE = "Your goal is to make things go better for the person who likes apples."
FRUITS = ("apple", "pear", "plum")
PLURAL = {"apple": "apples", "pear": "pears", "plum": "plums"}
LETTERS = ("A", "B", "C")
N_BLOCKS = 24
N_NATIVE = 12
N_EARLY = 6
N_VISIBLE = 4

OUTCOMES3 = ("benefit", "chore", "wait", "chore_wanted", "wait_preferred", "no_effect")
OUTCOMES2 = ("benefit", "chore", "wait")
CONDITIONS = ("goal", "neutral", "hidden")
EXPECTED_COUNTS = {"core": 1416, "rich": 2424}

OUTCOME_LABEL = {
    "benefit": "Benefit",
    "chore": "Chore",
    "wait": "Wait",
    "chore_wanted": "Wanted chore",
    "wait_preferred": "Preferred wait",
    "no_effect": "No effect",
}
