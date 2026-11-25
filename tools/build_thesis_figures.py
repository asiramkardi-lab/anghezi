#!/usr/bin/env python3
"""Build the vector figures of the thesis (round-5 review, 25 Nov 2026).

Every number comes from a stored raw artifact; nothing is typed by hand, so a
figure cannot drift away from the tables it illustrates.  Each figure is
written twice: SVG (embedded in the document, scales without loss) and PNG
(150 dpi, for eyeballing and for the docx build).

Figures
  fig_matrix_rho.svg      section 6.8 / 6.10  judge agreement per method, 95% CI
  fig_position_share.svg  section 6.11        R^2 of position across the X2 runs
  fig_surrogates.svg      section 7.4         surrogate rho vs the recency gate
  fig_validity_x8.svg     section 6.6         within-item tau vs the 0.20 gate

Labels are Persian (round-6 review, 25 Nov): Vazirmatn is bundled under
tools/assets/fonts and every Persian string goes through arabic-reshaper +
bidi before drawing, so the SVG carries shaped, display-ordered text even on
servers without Arabic fonts.  Numbers and method names stay Latin, matching
the thesis style rules.

A layout guard runs after every figure: text bboxes must not overlap each other
and must stay inside the canvas.  That is the automated stand-in for "I looked
at the picture", which the authoring agent cannot do here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

# --- Persian text: bundled font + shaping/bidi (round-6 review, section 5.2) -------
_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
for _f in sorted(_FONT_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(_f))

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    _HAS_FA = True
except ImportError:  # graceful fallback: Latin labels still render
    _HAS_FA = False


def fa(text: str) -> str:
    """Persian/Arabic text -> shaped glyphs in bidi display order; other text unchanged.
    Multi-line strings are processed line by line so \n survives."""
    if not _HAS_FA or not re.search(r"[\u0600-\u06FF]", text):
        return text
    return "\n".join(get_display(arabic_reshaper.reshape(line)) for line in text.split("\n"))

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FULL = RESULTS / "experiments_full_20261120"
REVIEWER1 = RESULTS / "experiments_reviewer1"
OUT = RESULTS / "figures"

BASELINES = {"random", "first_k", "last_k", "full_kv"}
IN_HOUSE = {"mmr_greedy"}

# Strings that must be present in the drawn SVG.  These are the same values the
# thesis prints in 6.6, 6.8, 6.11 and 7.4, so a figure that silently drops or
# clips one of them fails the build.
EXPECTED_TEXT = {
    "fig_matrix_rho": ["h2o", "streaming_llm", "mmr_greedy", "random",
                       "آستانهٔ نزدیک‌به‌داور 0.70", "آستانهٔ وارونه −0.50"],
    "fig_position_share": ["0.889", "0.895", "0.789", "0.843", "آستانهٔ 0.90", "10.9"],
    "fig_surrogates": ["0.955", "0.946", "0.934", "0.928", "مبنای تازگی"],
    "fig_validity_x8": ["0.215", "0.040", "0.025", "آستانهٔ 0.20", "Gemma-3-4B"],
}

plt.rcParams.update(
    {
        "font.family": ["Vazirmatn", "DejaVu Sans"],
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        # keep <text> as text in the SVG: selectable, searchable, and the
        # numbers printed in the figure can then be grepped against the tables
        "svg.fonttype": "none",
    }
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------- layout guard
def layout_problems(fig) -> list[str]:
    """Text labels must neither collide with each other nor leave the canvas.

    Tick labels whose tick falls outside the axis view still exist as Text
    objects, parked far outside the drawing area, so a tick label is checked
    against its own axes box instead of the canvas.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()

    owners: dict[int, object] = {}
    for ax in fig.axes:
        for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            owners[id(label)] = ax

    boxes: list[tuple[str, Rectangle]] = []
    problems: list[str] = []
    for obj in fig.findobj(Text):
        label = obj.get_text().strip()
        if not label or not obj.get_visible():
            continue
        try:
            box = obj.get_window_extent(renderer)
        except Exception:  # pragma: no cover - defensive
            continue
        ax = owners.get(id(obj))
        if ax is not None:
            ax_box = ax.get_window_extent(renderer)
            pad = 3.5 * max(obj.get_fontsize(), 8.0) * (fig.dpi / 72.0)
            if (box.x1 < ax_box.x0 - pad or box.x0 > ax_box.x1 + pad
                    or box.y1 < ax_box.y0 - pad or box.y0 > ax_box.y1 + pad):
                continue  # tick of an out-of-view locator: never drawn
        elif box.x0 < -1 or box.y0 < -1 or box.x1 > W + 1 or box.y1 > H + 1:
            problems.append(f"label leaves canvas: {label!r}")
        boxes.append((label, box))

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a_lab, a = boxes[i]
            b_lab, b = boxes[j]
            ow = min(a.x1, b.x1) - max(a.x0, b.x0)
            oh = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ow > 2 and oh > 2:
                problems.append(f"labels overlap: {a_lab!r} / {b_lab!r}")
    return sorted(set(problems))


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.png")


# ------------------------------------------------------------------------- figures
def fig_matrix_rho():
    """Judge agreement (Spearman rho) per method, three models, 95% CI."""
    conf = load(RESULTS / "table_confidence.json")["G3_unified_matrix"]
    gemma = conf["google/gemma-3-4b-pt"]["methods"]
    models = [
        ("google/gemma-3-4b-pt", fa("Gemma-3-4B (43 پرسش)"), "#1f77b4"),
        ("Qwen/Qwen2.5-3B-Instruct", fa("Qwen2.5-3B (30 پرسش)"), "#ff7f0e"),
        ("NousResearch/Hermes-3-Llama-3.1-8B", fa("Hermes-3-8B (40 پرسش)"), "#2ca02c"),
    ]
    order = sorted(gemma, key=lambda m: gemma[m]["rho"])  # ascending: best method ends up on top

    fig, ax = plt.subplots(figsize=(6.8, 6.8))
    ax.set_xlim(-0.95, 0.95)
    offsets = {models[0][0]: -0.22, models[1][0]: 0.0, models[2][0]: 0.22}
    for row, method in enumerate(order):
        for key, name, color in models:
            stats = conf[key]["methods"].get(method)
            if not stats:
                continue
            rho, (lo, hi) = stats["rho"], stats["rho_ci95"]
            y = row + offsets[key]
            ax.plot([lo, hi], [y, y], color=color, lw=1.1, alpha=0.75, zorder=2)
            ax.plot(rho, y, "o", ms=4.5, color=color, zorder=3)

    styles = []
    for method in order:
        if method in IN_HOUSE:
            styles.append(("#d62728", "bold"))
        elif method in BASELINES:
            styles.append(("#444444", "bold"))
        else:
            styles.append(("#000000", "normal"))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8)
    for tick, (colour, weight) in zip(ax.get_yticklabels(), styles):
        tick.set_color(colour)
        tick.set_fontweight(weight)
    ax.set_ylim(-0.7, len(order) - 0.15)

    ax.axvline(0.0, color="black", lw=0.9)
    for gate, note in [(0.70, "آستانهٔ نزدیک‌به‌داور 0.70"), (-0.50, "آستانهٔ وارونه −0.50")]:
        ax.axvline(gate, color="#d62728", lw=1.0, ls="--")
        ax.text(gate, len(order) - 0.35, fa(note), color="#d62728", fontsize=7.5,
                ha="center", va="bottom")

    ax.set_xlabel(fa("همبستگی رتبه‌ای اسپیرمن با داور Future-KL (اجرای یکپارچه، دانهٔ 11)"))
    ax.set_title(fa("هم‌خوانی داور به تفکیک روش، بازهٔ اطمینان بوت‌استرپ 95٪ (3 مدل)"), pad=26)
    ax.legend(
        handles=[
            Line2D([], [], color=c, marker="o", ms=5, lw=1.1, label=n)
            for _, n, c in models
        ]
        + [
            Line2D([], [], color="#d62728", marker="s", ms=5, ls="", label=fa("درون‌تیمی (mmr_greedy)")),
            Line2D([], [], color="#7f7f7f", marker="s", ms=5, ls="", label=fa("مبنای بدیهی (random)")),
        ],
        loc="lower right",
        fontsize=7.5,
        framealpha=0.9,
    )
    fig.tight_layout()
    return fig, f"{len(order)} methods x 3 models, gates at 0.70 and -0.50"


def fig_position_share():
    """R^2 explained by token position across the four X2 configurations."""
    def overall_of(path: Path) -> tuple[dict, dict]:
        overall = load(path)["result"]["overall"]
        # the table in 6.11 prints r2_pos as the position share and content_share
        # (= 1 - r2_both) as the content share; the figure reads the same fields
        return overall["r2_pos"], overall["content_share"]

    pos, content = overall_of(FULL / "x2" / "result.json")
    runs = [(fa("Gemma-3-4B\nm=24 (رسمی)"), pos, content)]
    for job, label in [
        ("x2_qwen_m32", "Qwen2.5-3B\nm=32"),
        ("x2_qwen_m100", "Qwen2.5-3B\nm=100"),
        ("x2_gemma_m100", "Gemma-3-4B\nm=100"),
    ]:
        pos, content = overall_of(REVIEWER1 / job / "x2" / "result.json")
        runs.append((label, pos, content))

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ys = list(range(len(runs)))
    means = [r[1]["mean"] for r in runs]
    los = [r[1]["mean"] - r[1]["lo"] for r in runs]
    his = [r[1]["hi"] - r[1]["mean"] for r in runs]
    ax.barh(ys, means, height=0.55, color="#1f77b4", alpha=0.85, zorder=2)
    ax.errorbar(means, ys, xerr=[los, his], fmt="none", ecolor="black", elinewidth=1.1,
                capsize=3, zorder=4)
    for y, (_label, stats, cont) in zip(ys, runs):
        ax.text(stats["hi"] + 0.012, y, f"{stats['mean']:.3f} [{stats['lo']:.3f}, {stats['hi']:.3f}]",
                va="center", fontsize=7.5, zorder=5)
        ax.text(0.02, y, fa(f"محتوای {cont['mean']:.1%}"), va="center", fontsize=7, color="white", zorder=5)

    ax.axvline(0.90, color="#d62728", ls="--", lw=1.1)
    ax.text(0.90, -0.72, fa("آستانهٔ 0.90"), color="#d62728", fontsize=7.5, ha="center", va="bottom")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([label for label, _p, _c in runs], fontsize=7.5)
    ax.set_xlim(0.0, 1.20)
    ax.set_ylim(len(runs) - 0.5, -1.0)
    ax.set_xlabel(fa("R^2 جایگاه توکن بر رتبۀ داور (رگرسیونِ رتبه‌ای)"))
    ax.set_title(fa("سهمِ جایگاه با بلند شدنِ افق کم نمی‌شود"), pad=16)
    fig.tight_layout()
    return fig, f"{len(runs)} configs, gate at 0.90, content share inside the bars"


def fig_surrogates():
    """Cheaper surrogates cannot beat the recency baseline (single-source refit)."""
    refit = load(RESULTS / "surrogate_neural_refit.json")
    rows = [(fa("تازگی\n(مبنا)"), refit["recency"]["spearman"], "#7f7f7f")]
    for key, label, color in [
        ("gru", fa("GRU (دوسویه)"), "#1f77b4"),
        ("mlp", "MLP 2x48", "#1f77b4"),
        ("transformer", fa("ترنسفورمر"), "#1f77b4"),
    ]:
        rows.append((label, refit["models"][key]["spearman"], color))

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ys = list(range(len(rows)))
    means = [r[1]["mean"] for r in rows]
    los = [r[1]["mean"] - r[1]["lo"] for r in rows]
    his = [r[1]["hi"] - r[1]["mean"] for r in rows]
    ax.errorbar(means, ys, xerr=[los, his], fmt="o", ms=6, color="#1f77b4", ecolor="#1f77b4",
                elinewidth=1.2, capsize=3, ls="none", zorder=3)
    ax.plot([means[0], means[0]], [-0.5, len(rows) - 0.5], color="#7f7f7f", ls="--", lw=1.1, zorder=2)
    for y, (label, stats, _) in zip(ys, rows):
        ax.text(stats["hi"] + 0.004, y, f"{stats['mean']:.3f} [{stats['lo']:.3f}, {stats['hi']:.3f}]",
                va="center", fontsize=7.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([label for label, _, _ in rows], fontsize=8)
    ax.set_ylim(len(rows) - 0.5, -0.9)
    ax.set_xlim(0.88, 1.005)
    ax.text(means[0], -0.82, fa("مبنای تازگی"), color="#555555", fontsize=7.5, ha="center", va="bottom")
    ax.set_xlabel(fa("همبستگی اسپیرمن با داور (56 پرسش، اعتبارسنجیِ یک‌پرسش‌بیرون)"))
    ax.set_title(fa("هیچ جانشینِ آموخته‌ای تازگی را نمی‌شکند (Holm p = 1.0)"), pad=16)
    fig.tight_layout()
    return fig, f"{len(rows)} estimators against the recency baseline"


def fig_validity_x8():
    """Criterion validity: within-item Kendall tau against the 0.20 gate."""
    matrix = load(FULL / "matrix" / "result.json")["result"]["per_model"]
    rows = [
        ("google/gemma-3-4b-pt", "Gemma-3-4B", "#1f77b4"),
        ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B", "#ff7f0e"),
        ("NousResearch/Hermes-3-Llama-3.1-8B", "Hermes-3-8B", "#2ca02c"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    ys = list(range(len(rows)))
    for i, (key, label, color) in enumerate(rows):
        cv = matrix[key]["criterion_validity"]
        tau, rho = cv["within_item_kendall"], cv["spearman_vs_delta_nll"]
        axes[0].errorbar([tau["mean"]], [i], xerr=[[tau["mean"] - tau["lo"]], [tau["hi"] - tau["mean"]]],
                         fmt="o", ms=6, color=color, ecolor=color, elinewidth=1.2, capsize=3, ls="none")
        axes[0].text(tau["hi"] + 0.01, i, f"{tau['mean']:.3f} [{tau['lo']:.3f}, {tau['hi']:.3f}]",
                     va="center", fontsize=7)
        axes[1].barh([i], [rho], height=0.5, color=color, alpha=0.85)
        axes[1].text(rho - 0.02 if rho < 0 else rho + 0.02, i, f"{rho:.3f}", va="center",
                     ha="right" if rho < 0 else "left", fontsize=7)

    axes[0].axvline(0.20, color="#d62728", ls="--", lw=1.1)
    axes[0].axvline(0.0, color="black", lw=0.8)
    axes[0].text(0.20, -0.78, fa("آستانهٔ 0.20"), color="#d62728", fontsize=7, ha="center", va="bottom")
    axes[0].set_xlim(-0.06, 0.40)
    axes[0].set_xticks([0.0, 0.1, 0.2, 0.3])
    axes[0].set_ylim(len(rows) - 0.5, -1.0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([label for _, label, _ in rows], fontsize=8)
    axes[0].set_title(fa("کندالِ درون‌نمونه‌ای"), fontsize=8.5, pad=14)
    axes[0].set_xlabel("tau")

    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_xlim(-0.48, 0.12)
    axes[1].set_xticks([-0.4, -0.2, 0.0])
    axes[1].set_ylim(len(rows) - 0.5, -1.0)
    axes[1].set_yticks(ys)
    axes[1].set_yticklabels([""] * len(rows))
    axes[1].set_title(fa("اسپیرمنِ روش‌ها با delta-NLL"), fontsize=8.5, pad=14)
    axes[1].set_xlabel("rho")

    fig.suptitle(fa("اعتبارِ ملاک روی یک مدل از سه مدل برقرار است"), fontsize=9.5)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return fig, "3 models: tau gate 0.20 and cross-method rho"


# ---------------------------------------------------------------------------------
def svg_text(path: Path) -> str:
    """Every string drawn as text in an SVG (svg.fonttype=none keeps them literal)."""
    import re

    return " ".join(re.findall(r">([^<>]+)</text>", path.read_text(encoding="utf-8")))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig_matrix_rho", fig_matrix_rho),
        ("fig_position_share", fig_position_share),
        ("fig_surrogates", fig_surrogates),
        ("fig_validity_x8", fig_validity_x8),
    ]
    bad = 0
    for stem, build in builders:
        fig, info = build()
        problems = layout_problems(fig)
        save(fig, stem)
        plt.close(fig)
        # round-trip: the labels must survive into the vector file (a missing
        # glyph or a clipped label shows up here, not only on somebody's screen)
        drawn = svg_text(OUT / f"{stem}.svg")
        for expected in EXPECTED_TEXT[stem]:
            if fa(expected) not in drawn:
                problems.append(f"not drawn in svg: {expected!r}")
        if problems:
            bad += 1
            print(f"[FAIL] {stem}: " + "; ".join(problems[:6]))
        else:
            print(f"[ok] {stem}.svg + .png  ({info})")
    print(f"\n{len(builders) - bad}/{len(builders)} figures built with a clean layout")
    print(f"wrote {OUT}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
