"""Generate P5 SGLang EAGLE-3 figures comparing MT-bench, English, and Urdu.

Preserves all existing P1 HF benchmark figures (`results/figures/benchmark_*.png`) and
adds four new EAGLE-3 figures (`results/figures/eagle3_*.png`):
  1. eagle3_en_ur_speedup.png      — Speedup across EAGLE-3 configs (MT-bench vs EN vs UR)
  2. eagle3_accept_and_t2d.png     — Per-position acceptance (pos 1-3) + 32k t2d vocab coverage
  3. eagle3_chars_per_sec_router.png — User-facing chars/sec: Baseline vs EAGLE-3 vs Router
  4. eagle3_hf_vs_sglang.png       — Eager HF (L4) vs SGLang EAGLE-3 (A100-40GB) speedup gap

Usage:
  uv run --with matplotlib --with pandas scripts/plot_eagle3.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

COLORS = {
    "en": "#1f77b4",
    "ur": "#d95f02",
    "mt": "#2ca02c",
    "router": "#6a3d9a",
}


def _style() -> None:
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


def plot_en_ur_speedup(
    mt_sum: pd.DataFrame, en_ur_sum: pd.DataFrame, out_path: Path
) -> None:
    """Figure 1: EAGLE-3 speedup across configs for MT-bench (80q), EN (12), and UR (12)."""
    order = [
        ("eagle3_s1_k1_d2", "Linear\n(s=1, k=1)"),
        ("eagle3_s2_k1_d3", "Linear\n(s=2, k=1)"),
        ("eagle3_s3_k1_d4", "Linear\n(s=3, k=1)"),
        ("eagle3_s5_k4_d8", "Tree\n(s=5, k=4, d=8)"),
    ]
    xs = list(range(len(order)))

    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    ax.axhline(
        1.0, color="#666666", linestyle="--", linewidth=1.2, label="1.0× break-even"
    )
    ax.axhline(
        1.68,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.3,
        label="AngelSlim published MT-bench (1.68×)",
    )

    en_vals = [
        float(
            en_ur_sum[(en_ur_sum["language"] == "en") & (en_ur_sum["condition"] == c)][
                "agg_speedup"
            ].iloc[0]
        )
        for c, _ in order
    ]
    ur_vals = [
        float(
            en_ur_sum[(en_ur_sum["language"] == "ur") & (en_ur_sum["condition"] == c)][
                "agg_speedup"
            ].iloc[0]
        )
        for c, _ in order
    ]

    ax.plot(
        xs,
        en_vals,
        marker="o",
        linewidth=2.4,
        markersize=8,
        color=COLORS["en"],
        label="English (our 12 prompts)",
    )
    ax.plot(
        xs,
        ur_vals,
        marker="s",
        linewidth=2.4,
        markersize=8,
        color=COLORS["ur"],
        label="Urdu (our 12 matched prompts)",
    )

    for x, y in zip(xs, en_vals, strict=True):
        ax.annotate(
            f"{y:.2f}×",
            (x, y),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=COLORS["en"],
        )
    for x, y in zip(xs, ur_vals, strict=True):
        ax.annotate(
            f"{y:.2f}×",
            (x, y),
            textcoords="offset points",
            xytext=(0, -16),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=COLORS["ur"],
        )

    # Overlay MT-bench (80q) points at 3:1:4 (x=2) and 5:4:8 (x=3)
    mt_points = [
        (2, "eagle3_s3_k1_d4"),
        (3, "eagle3_s5_k4_d8"),
    ]
    mt_xs, mt_ys = [], []
    for x, cond in mt_points:
        row = mt_sum[mt_sum["condition"] == cond]
        if not row.empty:
            mt_xs.append(x + 0.08)
            mt_ys.append(float(row["agg_speedup"].iloc[0]))
    ax.scatter(
        mt_xs,
        mt_ys,
        marker="D",
        s=70,
        color=COLORS["mt"],
        zorder=5,
        label="English MT-bench (80q reproduction)",
    )
    for x, y in zip(mt_xs, mt_ys, strict=True):
        ax.annotate(
            f"MT: {y:.2f}×",
            (x, y),
            textcoords="offset points",
            xytext=(8, -14),
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=COLORS["mt"],
        )

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in order])
    ax.set_xlim(-0.3, 3.65)
    ax.set_ylim(0.55, 1.88)
    ax.set_ylabel("End-to-End Speedup (vs. Vanilla SGLang)")
    ax.set_title("SGLang EAGLE-3 Speedup: English vs. Urdu (Qwen3-8B, A100-40GB)")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_accept_and_t2d(en_ur_sum: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Per-position acceptance (pos 1-3) + EAGLE-3 32k t2d vocab coverage."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))

    def _get_al(lang: str, cond: str) -> float:
        return float(
            en_ur_sum[
                (en_ur_sum["language"] == lang) & (en_ur_sum["condition"] == cond)
            ]["agg_accept_length"].iloc[0]
        )

    positions = [1, 2, 3]
    width = 0.34
    for idx, (lang, label) in enumerate((("en", "English"), ("ur", "Urdu"))):
        al1 = _get_al(lang, "eagle3_s1_k1_d2")
        al2 = _get_al(lang, "eagle3_s2_k1_d3")
        al3 = _get_al(lang, "eagle3_s3_k1_d4")
        pos_rates = [
            max(0.0, (al1 - 1.0) * 100.0),
            max(0.0, (al2 - al1) * 100.0),
            max(0.0, (al3 - al2) * 100.0),
        ]
        xs = [p + (idx - 0.5) * width for p in positions]
        bars = ax1.bar(
            xs, pos_rates, width=width, color=COLORS[lang], label=label, alpha=0.9
        )
        for bar, val in zip(bars, pos_rates, strict=True):
            ax1.annotate(
                f"{val:.1f}%",
                (bar.get_x() + bar.get_width() / 2, val),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color=COLORS[lang],
            )

    ax1.set_xticks(positions)
    ax1.set_xticklabels(["Position 1", "Position 2", "Position 3"])
    ax1.set_ylabel("Unconditional Acceptance Rate (%)")
    ax1.set_ylim(0, 70)
    ax1.set_title("Per-Position Acceptance (Linear EAGLE-3)")
    ax1.legend(loc="upper right")

    # Right panel: t2d 32k draft vocab coverage
    en_cov = (
        float(
            en_ur_sum[
                (en_ur_sum["language"] == "en")
                & (en_ur_sum["condition"] == "eagle3_s5_k4_d8")
            ]["mean_t2d_vocab_coverage"].iloc[0]
        )
        * 100.0
    )
    ur_cov = (
        float(
            en_ur_sum[
                (en_ur_sum["language"] == "ur")
                & (en_ur_sum["condition"] == "eagle3_s5_k4_d8")
            ]["mean_t2d_vocab_coverage"].iloc[0]
        )
        * 100.0
    )
    bars2 = ax2.bar(
        [0, 1],
        [en_cov, ur_cov],
        width=0.5,
        color=[COLORS["en"], COLORS["ur"]],
        alpha=0.9,
    )
    for bar, val, lang in zip(bars2, [en_cov, ur_cov], ("en", "ur"), strict=True):
        ax2.annotate(
            f"{val:.1f}%",
            (bar.get_x() + bar.get_width() / 2, val),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=COLORS[lang],
        )
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["English Outputs", "Urdu Outputs"])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Output Tokens Covered by 32k Draft Vocab (%)")
    ax2.set_title("Root Cause: EAGLE-3 Draft-Vocab (t2d) Coverage")
    ax2.annotate(
        "81.5% of Urdu output tokens\nare outside the 32k draft vocab\n(cannot be proposed by the draft head)",
        xy=(1, ur_cov + 12),
        xytext=(0.55, 62),
        ha="center",
        fontsize=9.2,
        arrowprops={"arrowstyle": "->", "color": COLORS["ur"], "lw": 1.4},
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#fff5ee",
            "edgecolor": COLORS["ur"],
        },
    )

    fig.suptitle(
        "Urdu vs. English Acceptance and Draft-Vocab Coverage (AngelSlim Qwen3-8B_eagle3)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chars_per_sec_router(en_ur_sum: pd.DataFrame, out_path: Path) -> None:
    """Figure 3: User-facing chars/sec — Vanilla vs EAGLE-3 vs Language-Aware Router."""

    def _cps(lang: str, cond: str) -> float:
        return float(
            en_ur_sum[
                (en_ur_sum["language"] == lang) & (en_ur_sum["condition"] == cond)
            ]["agg_chars_per_sec"].iloc[0]
        )

    en_base = _cps("en", "baseline")
    en_e3 = _cps("en", "eagle3_s5_k4_d8")
    ur_base = _cps("ur", "baseline")
    ur_e3 = _cps("ur", "eagle3_s5_k4_d8")

    # Router routes EN -> EAGLE-3 (5:4:8) and UR -> Vanilla baseline
    en_router = en_e3
    ur_router = ur_base

    labels = [
        "Vanilla SGLang\n(No Speculation)",
        "Always-On EAGLE-3\n(5:4:8 for All)",
        "Language-Aware\nRouter (Auto)",
    ]
    x = [0, 1, 2]
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    b_en = ax.bar(
        [p - width / 2 for p in x],
        [en_base, en_e3, en_router],
        width=width,
        color=COLORS["en"],
        label="English",
        alpha=0.9,
    )
    b_ur = ax.bar(
        [p + width / 2 for p in x],
        [ur_base, ur_e3, ur_router],
        width=width,
        color=COLORS["ur"],
        label="Urdu",
        alpha=0.9,
    )

    for bar in b_en:
        h = bar.get_height()
        ax.annotate(
            f"{h:.0f}",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=COLORS["en"],
        )
    for bar in b_ur:
        h = bar.get_height()
        ax.annotate(
            f"{h:.0f}",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=COLORS["ur"],
        )

    ax.annotate(
        f"Always-on gap: {en_e3 / ur_e3:.1f}×\n(Urdu -30% vs. vanilla)",
        xy=(1 + width / 2, ur_e3 + 22),
        xytext=(1.0, 260),
        ha="center",
        fontsize=9.5,
        arrowprops={"arrowstyle": "->", "color": COLORS["ur"], "lw": 1.3},
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#fff5ee",
            "edgecolor": COLORS["ur"],
        },
    )
    ax.annotate(
        "Router avoids 30% Urdu\nslowdown while keeping\nEnglish at 1.60×",
        xy=(2 + width / 2, ur_router + 22),
        xytext=(2.02, 305),
        ha="center",
        fontsize=9.2,
        arrowprops={"arrowstyle": "->", "color": COLORS["router"], "lw": 1.3},
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#f5f0fa",
            "edgecolor": COLORS["router"],
        },
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 740)
    ax.set_ylabel("User-Facing Speed (output characters / sec)")
    ax.set_title(
        "User-Facing Throughput & Impact of Language-Aware Routing (A100-40GB)"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hf_vs_sglang(
    hf_sum: pd.DataFrame, en_ur_sum: pd.DataFrame, out_path: Path
) -> None:
    """Figure 4: Eager HF 0.6B->8B (L4) vs SGLang EAGLE-3 (A100-40GB) best speedup."""
    hf_en = float(
        hf_sum[(hf_sum["language"] == "en") & (hf_sum["condition"] == "spec_k1")][
            "median_speedup"
        ].iloc[0]
    )
    hf_ur = float(
        hf_sum[(hf_sum["language"] == "ur") & (hf_sum["condition"] == "spec_k1")][
            "median_speedup"
        ].iloc[0]
    )
    sg_en = float(
        en_ur_sum[
            (en_ur_sum["language"] == "en")
            & (en_ur_sum["condition"] == "eagle3_s5_k4_d8")
        ]["agg_speedup"].iloc[0]
    )
    sg_ur = float(
        en_ur_sum[
            (en_ur_sum["language"] == "ur")
            & (en_ur_sum["condition"] == "eagle3_s5_k4_d8")
        ]["agg_speedup"].iloc[0]
    )

    regimes = [
        "Eager HF Assisted\nQwen3-0.6B → 8B (L4, best k=1)",
        "SGLang + EAGLE-3 (5:4:8)\n1-Layer Draft → Qwen3-8B (A100)",
    ]
    x = [0, 1]
    width = 0.32

    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    ax.axhline(
        1.0, color="#666666", linestyle="--", linewidth=1.2, label="1.0× break-even"
    )

    b_en = ax.bar(
        [p - width / 2 for p in x],
        [hf_en, sg_en],
        width=width,
        color=COLORS["en"],
        label="English",
        alpha=0.9,
    )
    b_ur = ax.bar(
        [p + width / 2 for p in x],
        [hf_ur, sg_ur],
        width=width,
        color=COLORS["ur"],
        label="Urdu",
        alpha=0.9,
    )

    for bar, col in (
        *[(b, COLORS["en"]) for b in b_en],
        *[(b, COLORS["ur"]) for b in b_ur],
    ):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}×",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=10.5,
            fontweight="bold",
            color=col,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylim(0, 1.85)
    ax.set_ylabel("End-to-End Speedup (vs. Target-Only Baseline)")
    ax.set_title("Serving Engine & Draft Architecture: HF Eager vs. SGLang EAGLE-3")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mt_sum = pd.read_csv(RESULTS_DIR / "eagle3_mtbench_summary.csv")
    en_ur_sum = pd.read_csv(RESULTS_DIR / "eagle3_en_ur_summary.csv")
    hf_sum = pd.read_csv(RESULTS_DIR / "benchmark_summary.csv")

    _style()
    plot_en_ur_speedup(mt_sum, en_ur_sum, FIG_DIR / "eagle3_en_ur_speedup.png")
    plot_accept_and_t2d(en_ur_sum, FIG_DIR / "eagle3_accept_and_t2d.png")
    plot_chars_per_sec_router(en_ur_sum, FIG_DIR / "eagle3_chars_per_sec_router.png")
    plot_hf_vs_sglang(hf_sum, en_ur_sum, FIG_DIR / "eagle3_hf_vs_sglang.png")
    print(f"Saved 4 EAGLE-3 figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()
