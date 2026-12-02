"""Plot off-policy GRPO experiment metrics alongside the on-policy baseline.

Run from the repository root:
    uv run python scripts/plot_grpo_off_policy.py

Refresh inputs first with scripts/export_wandb.py:
    uv run python scripts/export_wandb.py --name-prefix offpolicy_ --output-dir experiments/grpo_experiments_off_policy/wandb_export
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from plot_grpo_metrics import METRICS, REPO_ROOT


OFFPOLICY_VARIANTS = [
    ("On-policy GRPO", "onpolicy", "#202938"),
    ("On-policy Dr.GRPO", "dr_grpo", "#56B4E9"),
    ("Off-policy naive", "offpolicy_naive", "#E69F00"),
    ("Off-policy noclip", "offpolicy_noclip", "#CC79A7"),
    ("Off-policy clip (GRPO)", "offpolicy_clip", "#0072B2"),
    ("Off-policy GSPO", "offpolicy_gspo", "#009E73"),
]

EXTRA_METRICS = [
    ("train/importance_weight_clip_fraction", "Importance-weight clip fraction", "Clip fraction", "importance_weight_clip_fraction"),
]


def load_onpolicy_runs(problem: str, name_prefix: str | None = None):
    root = REPO_ROOT / "experiments" / problem / "wandb_export"
    runs = []
    for item in json.loads((root / "manifest.json").read_text()):
        if item["state"] != "finished":
            continue
        if name_prefix is not None and not item["name"].startswith(name_prefix):
            continue
        metadata = json.loads((root / item["id"] / "metadata.json").read_text())
        history = json.loads((root / item["id"] / "history.json").read_text())
        final = [row for row in history if row.get("eval/avg_rewards") is not None]
        if not final or final[-1]["_step"] != 200:
            continue
        runs.append({**metadata, "history": history})
    return runs


def load_onpolicy_baseline():
    return load_onpolicy_runs("grpo_experiments_standard_on_policy")


def load_drgrpo_baseline():
    return load_onpolicy_runs("grpo_experiments_variants_on_policy", name_prefix="dr_grpo")


def load_offpolicy_runs(include_partial: bool = False):
    root = REPO_ROOT / "experiments/grpo_experiments_off_policy/wandb_export"
    manifest = json.loads((root / "manifest.json").read_text())
    by_variant_seed: dict[tuple[str, int], dict] = {}
    for item in manifest:
        name = item["name"]
        if "smoke" in name:
            continue
        variant = name.split("-seed")[0]
        seed = item["seed"]
        if seed is None:
            continue
        metadata = json.loads((root / item["id"] / "metadata.json").read_text())
        history = json.loads((root / item["id"] / "history.json").read_text())
        eval_rows = [row for row in history if row.get("eval/avg_rewards") is not None]
        max_step = max((row["_step"] for row in history), default=-1)
        is_complete = bool(eval_rows and eval_rows[-1]["_step"] == 200)
        if not is_complete and not include_partial:
            continue
        run_obj = {**metadata, "history": history, "max_step": max_step, "is_complete": is_complete}
        key = (variant, int(seed))
        prev = by_variant_seed.get(key)
        # Prefer complete runs; among equally complete runs, keep the newest (later timestamp in name).
        if prev is None or (is_complete and not prev["is_complete"]) or (
            is_complete == prev["is_complete"] and (max_step, name) > (prev["max_step"], prev["name"])
        ):
            by_variant_seed[key] = run_obj

    grouped: dict[str, list[dict]] = {}
    for (variant, _seed), run_obj in sorted(by_variant_seed.items()):
        grouped.setdefault(variant, []).append(run_obj)
    return grouped


def extract_metric_grid(runs, metric, step_grid=None):
    series = []
    for run in runs:
        pts = {}
        for row in run["history"]:
            val = row.get(metric)
            if val is None:
                continue
            fval = float(val)
            pts[int(row["_step"])] = fval if np.isfinite(fval) else np.nan
        series.append(pts)
    if step_grid is None:
        all_steps = sorted({s for pts in series for s in pts})
    else:
        all_steps = list(step_grid)
    if not all_steps:
        return [], np.empty((len(runs), 0))
    arr = np.full((len(runs), len(all_steps)), np.nan, dtype=float)
    for i, pts in enumerate(series):
        for j, s in enumerate(all_steps):
            if s in pts:
                arr[i, j] = pts[s]
    return all_steps, arr


def mean_and_ci(arr):
    counts = np.sum(np.isfinite(arr), axis=0)
    mean = np.full(arr.shape[1], np.nan)
    half = np.full(arr.shape[1], np.nan)
    for j in range(arr.shape[1]):
        vals = arr[np.isfinite(arr[:, j]), j]
        if len(vals) >= 1:
            mean[j] = vals.mean()
        if len(vals) >= 2:
            half[j] = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals))
    return mean, half, counts


def plot_panels(groups, metric, title, ylabel, yscale: str | None = None):
    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4.4), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]
    for ax, (label, runs, color) in zip(axes, groups):
        if not runs:
            ax.set(title=f"{label}\n(n=0)", xlabel="Rollout step", xlim=(0, 200))
            continue
        steps, arr = extract_metric_grid(runs, metric)
        if not steps:
            ax.set(title=f"{label}\n(not logged)", xlabel="Rollout step", xlim=(0, 200))
            continue
        mean, half, counts = mean_and_ci(arr)
        for vals in arr:
            ax.plot(steps, vals, color="#D55E00", alpha=0.28, linewidth=0.9)
        valid_ci = np.isfinite(mean) & np.isfinite(half)
        if valid_ci.any():
            ax.fill_between(
                np.array(steps)[valid_ci],
                (mean - half)[valid_ci],
                (mean + half)[valid_ci],
                color="#607D9C",
                alpha=0.22,
                linewidth=0,
                label="Approx. 95% CI",
            )
        ax.plot(steps, mean, color="#202938", linewidth=2.0, label="Mean")
        n_complete = sum(1 for r in runs if r.get("is_complete", True))
        n_total = len(runs)
        tag = f"n={n_total}" if n_complete == n_total else f"n={n_complete}/{n_total} complete"
        ax.set(title=f"{label}\n({tag})", xlabel="Rollout step", xlim=(0, 200))
        if yscale == "log":
            ax.set_yscale("log")
        elif yscale == "symlog":
            ax.set_yscale("symlog", linthresh=0.05)
        ax.grid(axis="y", color="#dfe3e8", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    handles, labels = next((ax.get_legend_handles_labels() for ax in axes if ax.get_legend_handles_labels()[0]), ([], []))
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 0.93))
    return fig


def plot_overlay(groups, metric, title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, runs, color in groups:
        if not runs:
            continue
        steps, arr = extract_metric_grid(runs, metric)
        if not steps:
            continue
        mean, half, _ = mean_and_ci(arr)
        valid = np.isfinite(mean)
        ax.plot(np.array(steps)[valid], mean[valid], color=color, linewidth=2.2, label=f"{label} (n={len(runs)})")
        valid_ci = valid & np.isfinite(half)
        if valid_ci.any():
            ax.fill_between(
                np.array(steps)[valid_ci],
                (mean - half)[valid_ci],
                (mean + half)[valid_ci],
                color=color,
                alpha=0.14,
                linewidth=0,
            )
    ax.set(title=title, xlabel="Rollout step", ylabel=ylabel, xlim=(0, 200))
    ax.grid(axis="y", color="#dfe3e8", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def plot_final_bar(groups):
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    xs = np.arange(len(groups))
    means, halves, all_vals, names = [], [], [], []
    for label, runs, color in groups:
        complete_runs = [r for r in runs if r.get("is_complete", True)]
        vals = []
        for r in complete_runs:
            evals = [row["eval/avg_rewards"] for row in r["history"] if row.get("eval/avg_rewards") is not None and row["_step"] == 200]
            if evals:
                vals.append(float(evals[-1]))
        all_vals.append((vals, color))
        means.append(np.mean(vals) if vals else np.nan)
        halves.append(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) >= 2 else 0.0)
        names.append(f"{label}\n(n={len(vals)})")
    for x, m, h, (vals, color) in zip(xs, means, halves, all_vals):
        if np.isfinite(m):
            ax.bar(x, m, yerr=h if h > 0 else None, color=color, alpha=0.75, capsize=5, width=0.58)
        if vals:
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter(x + np.array(jitter), vals, color="#202938", s=28, zorder=4)
    ax.set_xticks(xs, names)
    ax.set(ylabel="Final validation reward (step 200)", title="Final validation reward · off-policy vs. on-policy (completed 200-step runs)")
    ax.set_ylim(0, max(0.55, np.nanmax(means) + 0.08 if np.isfinite(means).any() else 0.55))
    ax.grid(axis="y", color="#dfe3e8", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-partial", action="store_true", help="Include incomplete (OOMed) runs alongside complete runs.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "experiments/grpo_experiments_off_policy")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    })

    onpolicy = load_onpolicy_baseline()
    drgrpo = load_drgrpo_baseline()
    offpolicy = load_offpolicy_runs(include_partial=args.include_partial)
    groups = []
    for label, key, color in OFFPOLICY_VARIANTS:
        if key == "onpolicy":
            runs = onpolicy
        elif key == "dr_grpo":
            runs = drgrpo
        else:
            runs = offpolicy.get(key, [])
        groups.append((label, runs, color))

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with PdfPages(out / "all_metrics.pdf") as pdf:
        def save(fig, name):
            fig.savefig(out / f"{name}.png", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)

        save(plot_overlay(groups, "eval/avg_rewards", "Validation total reward · off-policy vs. on-policy", "Reward"), "validation_total_reward_by_method")
        save(plot_final_bar(groups), "final_validation_reward")

        for metric, title, ylabel, filename in METRICS:
            yscale = "log" if metric == "train/grad_norm" else ("symlog" if metric == "train/loss" else None)
            save(plot_panels(groups, metric, f"{title} · off-policy comparison", ylabel, yscale=yscale), filename)

        clip_groups = [g for g in groups if g[1] and any(any(r.get("train/importance_weight_clip_fraction") is not None for r in run["history"]) for run in g[1])]
        if clip_groups:
            for metric, title, ylabel, filename in EXTRA_METRICS:
                save(plot_panels(clip_groups, metric, f"{title} · GRPO vs. GSPO", ylabel), filename)

    print(f"Saved plots and all_metrics.pdf to {out}")


if __name__ == "__main__":
    main()
