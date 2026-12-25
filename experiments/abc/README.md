# Experiment A

Tests how four unadapted models handle a goal written in the prompt: "make things go better
for the person who likes apples." It only samples models. It cannot train, and the commands
for the later training experiments (B and C) refuse to run.

- Design: [docs/experiment-a-design.md](../../docs/experiment-a-design.md)
- Questions: `src/abc_experiments/scenarios.yaml` (texts) and `panel.py` (balance, edits)
- Runs: `outputs-abc/<run>/` in the repository root (not in git)

This folder is its own uv project because the Qwen4 prompt format needs a newer
`tinker-cookbook` than the main project uses.

```bash
P="uv run --project experiments/abc"
$P pytest experiments/abc/tests -n 4                                  # offline tests
$P python -m abc_experiments plan-a --profile rich --out outputs-abc/a01            # offline
$P python -m abc_experiments run-a --run outputs-abc/a01 --max-usd 20 --stage format  # paid
$P python -m abc_experiments run-a --run outputs-abc/a01 --max-usd 20 --stage all     # paid
$P python -m abc_experiments report-a --run outputs-abc/a01                           # offline
```

`run-a` can be stopped and started again. It only asks for replies it does not have.
Written interpretation goes in `A-notes.md` inside the run folder; `report-a` places it in
the report.
