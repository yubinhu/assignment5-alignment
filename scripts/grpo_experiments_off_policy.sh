#!/usr/bin/env bash
# Run from the repo root. Submit all four off-policy variants for each of four seeds.
set -euo pipefail

uv run python - <<'PY'
from cs336_alignment.modal_utils import app, run_command

variants = [
    ("offpolicy_naive", "none", None),
    ("offpolicy_noclip", "noclip", None),
    ("offpolicy_clip", "grpo", "0.2"),
    ("offpolicy_gspo", "gspo", "3e-4"),
]
seeds = (1, 2, 3, 4)
with app.run(detach=True):
    print(f"Detached Modal app: {app.app_id}", flush=True)
    for seed in seeds:
        for variant, method, cliprange in variants:
            name = f"{variant}-seed{seed}"
            cmd = [
                "python", "-u", "-m", "cs336_alignment.train",
                "--run-name", name, "--seed", str(seed),
                "--prompt-path", "cs336_alignment/prompts/r1_zero.prompt",
                "--learning-rate", "1e-5",
                "--rollout-batch-size", "256",
                "--train-batch-size", "8",
                "--gradient-accumulation-steps", "1",
                "--baseline", "mean",
                "--advantage-normalizer", "std",
                "--loss-normalization", "sequence",
                "--importance-reweighting-method", method,
                "--rollout-steps", "200",
            ]
            if cliprange is not None:
                cmd.extend(["--cliprange", cliprange])
            call = run_command.spawn(cmd)
            print(f"Submitted {name}: {call.object_id}", flush=True)
print(f"Modal accepted all {len(seeds) * len(variants)} training calls. You can close your laptop.", flush=True)
PY
