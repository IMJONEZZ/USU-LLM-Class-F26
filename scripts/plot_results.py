"""Generate publication-quality figures from P1 speculative decoding benchmark CSVs.

Usage:
  uv run --with matplotlib --with pandas scripts/plot_results.py --prefix benchmark
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
COLORS = {"en": "#1f77b4", "ur": "#d95f02"}
LABELS = {"en": "English", "ur": "Urdu"}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
        }
    )


def plot_speedup_vs_k(
    per_prompt: pd.DataFrame, out_path: Path, *, model_label: str = "Qwen3-0.6B → 8B"
) -> None:
    """Figure 1: Wall-clock speedup vs draft length k (English vs Urdu)."""
    spec = per_prompt[per_prompt["k"] > 0].copy()
    k_vals = sorted(spec["k"].unique())

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.axhline(
        1.0, color="#666666", linestyle="--", linewidth=1.2, label="1.0x break-even"
    )

    all_ys: list[float] = [1.0]
    for lang in ("en", "ur"):
        sub = spec[spec["language"] == lang]
        medians = [sub[sub["k"] == k]["speedup"].median() for k in k_vals]
        q25 = [sub[sub["k"] == k]["speedup"].quantile(0.25) for k in k_vals]
        q75 = [sub[sub["k"] == k]["speedup"].quantile(0.75) for k in k_vals]
        all_ys.extend(q25)
        all_ys.extend(q75)
        yerr = [
            [max(0.0, m - lo) for m, lo in zip(medians, q25, strict=True)],
            [max(0.0, hi - m) for m, hi in zip(medians, q75, strict=True)],
        ]
        offset = -0.06 if lang == "en" else 0.06
        xs = [k + offset for k in k_vals]
        ax.errorbar(
            xs,
            medians,
            yerr=yerr,
            marker="o",
            linewidth=2.2,
            markersize=7,
            capsize=4,
            color=COLORS[lang],
            label=f"{LABELS[lang]} (median, IQR)",
        )
        y_off = 10 if lang == "en" else -16
        for x, y in zip(xs, medians, strict=True):
            ax.annotate(
                f"{y:.2f}x",
                (x, y),
                textcoords="offset points",
                xytext=(0, y_off),
                ha="center",
                fontsize=9.5,
                color=COLORS[lang],
                fontweight="bold",
            )

    lo_y, hi_y = min(all_ys), max(all_ys)
    pad = max(0.05, (hi_y - lo_y) * 0.16)
    ax.set_ylim(lo_y - pad, hi_y + pad)
    ax.set_xticks(k_vals)
    ax.set_xticklabels([f"k = {k}" for k in k_vals])
    ax.set_xlabel("Pinned Draft Length (k)")
    ax.set_ylabel("End-to-End Speedup (vs. Target-Only Baseline)")
    ax.set_title(f"Speculative Decoding Speedup vs. Draft Length ({model_label})")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_acceptance_vs_k(per_prompt: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Exact greedy acceptance rate & mean accepted tokens/step vs k."""
    spec = per_prompt[per_prompt["k"] > 0].copy()
    k_vals = sorted(spec["k"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7))

    for lang in ("en", "ur"):
        sub = spec[spec["language"] == lang]
        y_off = 10 if lang == "en" else -16
        acc_means = [
            sub[sub["k"] == k]["acceptance_rate"].mean() * 100.0 for k in k_vals
        ]
        acc_stds = [sub[sub["k"] == k]["acceptance_rate"].std() * 100.0 for k in k_vals]
        ax1.errorbar(
            k_vals,
            acc_means,
            yerr=acc_stds,
            marker="o",
            linewidth=2.2,
            markersize=7,
            capsize=4,
            color=COLORS[lang],
            label=LABELS[lang],
        )
        for k, y in zip(k_vals, acc_means, strict=True):
            ax1.annotate(
                f"{y:.1f}%",
                (k, y),
                textcoords="offset points",
                xytext=(0, y_off),
                ha="center",
                fontsize=9.5,
                color=COLORS[lang],
                fontweight="bold",
            )

        tau_means = [
            sub[sub["k"] == k]["mean_accepted_per_step"].mean() for k in k_vals
        ]
        tau_stds = [sub[sub["k"] == k]["mean_accepted_per_step"].std() for k in k_vals]
        ax2.errorbar(
            k_vals,
            tau_means,
            yerr=tau_stds,
            marker="s",
            linewidth=2.2,
            markersize=7,
            capsize=4,
            color=COLORS[lang],
            label=LABELS[lang],
        )
        for k, y in zip(k_vals, tau_means, strict=True):
            ax2.annotate(
                f"{y:.2f}",
                (k, y),
                textcoords="offset points",
                xytext=(0, y_off),
                ha="center",
                fontsize=9.5,
                color=COLORS[lang],
                fontweight="bold",
            )

    ax1.set_xticks(k_vals)
    ax1.set_xticklabels([f"k = {k}" for k in k_vals])
    ax1.set_xlabel("Pinned Draft Length (k)")
    ax1.set_ylabel("Draft Token Acceptance Rate (%)")
    ax1.set_title("Per-Token Acceptance Rate vs. k")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="upper right")

    ax2.set_xticks(k_vals)
    ax2.set_xticklabels([f"k = {k}" for k in k_vals])
    ax2.set_xlabel("Pinned Draft Length (k)")
    ax2.set_ylabel("Mean Accepted Draft Tokens / Step")
    ax2.set_title("Mean Accepted Tokens per Verification Step")
    ax2.set_ylim(0, max(k_vals) * 0.72 + 0.4)
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Exact Greedy Draft Acceptance (Teacher-Forced Replay)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chars_per_sec(per_prompt: pd.DataFrame, out_path: Path) -> None:
    """Figure 3: User-facing output throughput (characters/sec) per language & mode."""
    conditions = ["baseline"] + [
        f"spec_k{k}" for k in sorted(per_prompt[per_prompt["k"] > 0]["k"].unique())
    ]
    cond_labels = ["Baseline"] + [
        f"Spec k={k}" for k in sorted(per_prompt[per_prompt["k"] > 0]["k"].unique())
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    width = 0.35
    x = list(range(len(conditions)))

    for idx, lang in enumerate(("en", "ur")):
        sub = per_prompt[per_prompt["language"] == lang]
        vals = [
            sub[sub["condition"] == c]["chars_per_sec"].median() for c in conditions
        ]
        offsets = [pos + (idx - 0.5) * width for pos in x]
        bars = ax.bar(
            offsets,
            vals,
            width=width,
            color=COLORS[lang],
            label=LABELS[lang],
            alpha=0.9,
        )
        for bar, val in zip(bars, vals, strict=True):
            ax.annotate(
                f"{val:.0f}",
                (bar.get_x() + bar.get_width() / 2, val),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color=COLORS[lang],
            )

    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels)
    ax.set_ylabel("Output Throughput (characters / second)")
    ax.set_title("User-Facing Output Speed: Characters/sec (English vs. Urdu)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_tokens_per_char(
    per_prompt: pd.DataFrame, out_path: Path, *, tokenizer_label: str = "Qwen3"
) -> None:
    """Figure 4: Tokenizer fertility (tokens/character) on matched baseline outputs."""
    base = per_prompt[per_prompt["condition"] == "baseline"].copy()
    en_vals = base[base["language"] == "en"]["tokens_per_char"]
    ur_vals = base[base["language"] == "ur"]["tokens_per_char"]
    ratio = ur_vals.mean() / en_vals.mean()

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    positions = [0, 1]
    bp = ax.boxplot(
        [en_vals, ur_vals],
        positions=positions,
        widths=0.42,
        patch_artist=True,
        medianprops={"color": "#111111", "linewidth": 2.0},
    )
    for patch, lang in zip(bp["boxes"], ("en", "ur"), strict=True):
        patch.set_facecolor(COLORS[lang])
        patch.set_alpha(0.35)

    for pos, (vals, lang) in enumerate(((en_vals, "en"), (ur_vals, "ur"))):
        jitter = [(i - len(vals) / 2) * 0.012 for i in range(len(vals))]
        ax.scatter(
            [pos + j for j in jitter],
            vals,
            color=COLORS[lang],
            s=42,
            zorder=3,
            label=f"{LABELS[lang]} mean = {vals.mean():.3f} tok/char",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(["English", "Urdu"])
    ax.set_ylabel("Tokens per Output Character (lower = more efficient)")
    ax.set_title(
        f"{tokenizer_label} Tokenizer Fertility Tax (Urdu / English = {ratio:.2f}x)"
    )
    ax.annotate(
        f"Measured output UR/EN ratio: {ratio:.2f}x\n(Parallel-corpus ref: ~2.72x)",
        xy=(0.05, ur_vals.mean() * 0.72),
        ha="left",
        fontsize=9.5,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#f7f7f7",
            "edgecolor": "#ccc",
        },
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot speculative decoding results.")
    parser.add_argument(
        "--prefix", default="benchmark", help="CSV file prefix in results/"
    )
    parser.add_argument(
        "--model-label",
        default="Qwen3-0.6B → 8B",
        help="Model pair label shown in plot titles",
    )
    parser.add_argument(
        "--tokenizer-label",
        default="Qwen3",
        help="Tokenizer label shown in Figure 4 title",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory containing benchmark CSV files",
    )
    args = parser.parse_args()

    per_prompt_path = args.results_dir / f"{args.prefix}_per_prompt.csv"
    if not per_prompt_path.exists():
        raise SystemExit(f"Missing CSV: {per_prompt_path}")

    df = pd.read_csv(per_prompt_path)
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    _apply_style()
    plot_speedup_vs_k(
        df,
        fig_dir / f"{args.prefix}_speedup_vs_k.png",
        model_label=args.model_label,
    )
    plot_acceptance_vs_k(df, fig_dir / f"{args.prefix}_acceptance_vs_k.png")
    plot_chars_per_sec(df, fig_dir / f"{args.prefix}_chars_per_sec.png")
    plot_tokens_per_char(
        df,
        fig_dir / f"{args.prefix}_tokens_per_char.png",
        tokenizer_label=args.tokenizer_label,
    )
    print(f"Saved 4 figures to {fig_dir}/")


if __name__ == "__main__":
    main()
