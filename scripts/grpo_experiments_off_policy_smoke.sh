#!/usr/bin/env bash
# Run from the repo root. Quick smoke test for off-policy GRPO & GSPO before full sweep.
set -euo pipefail

uv run python - <<'PY'
from cs336_alignment.modal_utils import app, run_command

variants = [
    ("offpolicy_clip_smoke", "grpo", "0.2"),
    ("offpolicy_gspo_smoke", "gspo", "3e-4"),
]
with app.run(detach=True):
    print(f"Detached Modal app: {app.app_id}", flush=True)
    for name, method, cliprange in variants:
        cmd = [
            "python", "-u", "-m", "cs336_alignment.train",
            "--run-name", name, "--seed", "1",
            "--prompt-path", "cs336_alignment/prompts/r1_zero.prompt",
            "--learning-rate", "1e-5",
            "--rollout-batch-size", "256",
            "--train-batch-size", "8",
            "--gradient-accumulation-steps", "1",
            "--baseline", "mean",
            "--advantage-normalizer", "std",
            "--loss-normalization", "sequence",
            "--importance-reweighting-method", method,
            "--cliprange", cliprange,
            "--rollout-steps", "10",
            "--n-valid-examples", "256",
        ]
        call = run_command.spawn(cmd)
        print(f"Submitted {name}: {call.object_id}", flush=True)
print(f"Modal accepted {len(variants)} smoke-test calls.", flush=True)
PY
