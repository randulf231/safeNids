"""Paper figures, drawn only from result files (no numbers typed in here).

    python -m nids.figures experiments paper/figures

Reads experiments/runs/mlp_seed0/{metrics,attacks}.json for the baseline and
attack figures, and experiments/defense_summary.json (if present) for the
defense figures. Writes PNGs at 300 dpi sized for an IEEE column (3.5 in) or
page width (7.16 in).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

COL, PAGE = 3.5, 7.16
INK, INK2, GRID = "#191919", "#5c6670", "#e3e7ec"
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#008a17", "#66758a"
DEF_STYLE = {  # defense -> (label, colour, marker); same meaning as the web app
    "none": ("No defense", GREY, "o"),
    "noise": ("Noise injection", BLUE, "s"),
    "adv": ("Adversarial training", GREEN, "^"),
}
FAMILY = {
    "brute_force_write": "Brute-force write", "query_flooding": "Query flooding", "replay": "Replay",
    "frame_stacking": "Frame stacking", "payload_injection": "Payload injection", "recon": "Recon",
    "length_manipulation": "Length manipulation", "delay_response": "Delay response",
    "false_data_injection": "False data injection", "benign": "Benign",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name)
    plt.close(fig)
    print("wrote", out / name)


def _pct(ax, axis="y"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def attack_curve(atk: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    for kind, label, color, marker in (("fgsm", "FGSM", ORANGE, "s"), ("pgd", "PGD-20", BLUE, "o")):
        rows = atk["attacks"][kind]
        xs = [r["epsilon"] for r in rows]
        ys = [r["evasion_rate"] for r in rows]
        ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=4.5, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
        ax.annotate(f"{label} {ys[-1]:.1%}", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [f"{x:g}" for x in xs])
    ax.set_xlabel(r"Perturbation budget $\epsilon$ (standardized $L_2$)")
    ax.set_ylabel("Evasion rate")
    ax.set_ylim(0, max(0.25, max(ys) * 1.15))
    ax.set_xlim(xs[0] / 1.3, xs[-1] * 2.2)
    _pct(ax)
    ax.legend(loc="upper left")
    _save(fig, out, "fig-attack-curve.png")


def _hbar(ax, labels, values, color, fmt, xmax=None):
    pos = range(len(labels))
    ax.barh(list(pos), values, color=color, height=0.62, edgecolor="white", linewidth=0.8)
    ax.set_yticks(list(pos), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    top = xmax or max(values) * 1.18 or 1
    ax.set_xlim(0, top)
    for i, v in enumerate(values):
        ax.text(v + top * 0.01, i, fmt(v), va="center", fontsize=6.8, color=INK)


def attack_family(atk: dict, out: Path) -> None:
    last = atk["attacks"]["pgd"][-1]
    fams = sorted(last["per_family"].items(), key=lambda kv: -kv[1]["evasion_rate"])
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    _hbar(ax, [f"{FAMILY.get(k, k)} (n={v['n']:,})" for k, v in fams],
          [v["evasion_rate"] for _, v in fams], BLUE, lambda v: f"{v:.1%}", xmax=0.6)
    _pct(ax, "x")
    ax.set_xlabel(f"PGD-20 evasion rate at $\\epsilon$={last['epsilon']:g}")
    _save(fig, out, "fig-attack-family.png")


def perclass_f1(met: dict, out: Path) -> None:
    pc = {k: v for k, v in met["test"]["per_class"].items() if k in FAMILY}
    rows = sorted(pc.items(), key=lambda kv: -kv[1]["f1-score"])
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    _hbar(ax, [f"{FAMILY[k]} (n={int(v['support']):,})" for k, v in rows],
          [v["f1-score"] for _, v in rows], BLUE, lambda v: f"{v:.2f}", xmax=1.15)
    ax.axvline(met["test"]["macro_f1"], color=ORANGE, lw=1.2, ls="--")
    ax.text(met["test"]["macro_f1"], -0.9, f"macro-F1 {met['test']['macro_f1']:.3f}", ha="center",
            fontsize=6.8, color=INK)
    ax.set_xlabel("Test F1 score (baseline detector)")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    _save(fig, out, "fig-perclass-f1.png")


def architecture(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(PAGE, 1.45))
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20)
    steps = [
        ("Dataset", "CIC-Modbus-2023\n170 pcaps + logs"),
        ("Parser +\nlabeler", "30.8M labeled\nmessages"),
        ("Features +\nsplit", "30 features,\ntime-ordered"),
        ("PyTorch MLP", "none / noise /\nadv. training"),
        ("Constrained\nattacks", "FGSM, PGD on\n5 features"),
        ("FastAPI +\nReact", "SafeNIDS\nweb system"),
    ]
    w, gap = 14.2, (100 - 6 * 14.2) / 5
    for i, (title, sub) in enumerate(steps):
        x = i * (w + gap)
        color = BLUE if i < 3 else (GREEN if i == 3 else (ORANGE if i == 4 else GREY))
        ax.add_patch(FancyBboxPatch((x, 3), w, 14, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor="white", edgecolor=color, linewidth=1.4))
        ax.add_patch(FancyBboxPatch((x, 14.2), w, 2.8, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor=color, edgecolor=color, linewidth=1.4))
        ax.text(x + w / 2, 10.9, title, ha="center", va="center", fontsize=6.6, weight="bold", color=INK,
                linespacing=1.0)
        ax.text(x + w / 2, 6.3, sub, ha="center", va="center", fontsize=5.9, color=INK2, linespacing=1.05)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.4, 10), (x + w + gap - 0.4, 10), arrowstyle="-|>",
                                         mutation_scale=8, color=INK2, linewidth=1))
    _save(fig, out, "fig-architecture.png")


def _mean(s):
    return s["mean"], (s["std"] or 0.0)


def defense_curve(summ: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.2), sharey=True)
    for ax, kind, title in ((axes[0], "fgsm", "FGSM"), (axes[1], "pgd", "PGD-20")):
        placed: list[float] = []
        for name, (label, color, marker) in DEF_STYLE.items():
            if name not in summ["defenses"]:
                continue
            rows = summ["defenses"][name]["attack"][kind]
            xs = [r["epsilon"] for r in rows]
            m = [_mean(r["evasion_rate"])[0] for r in rows]
            s = [_mean(r["evasion_rate"])[1] for r in rows]
            ax.fill_between(xs, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(xs, m, color=color, lw=2, marker=marker, ms=4.5, label=label,
                    markeredgecolor="white", markeredgewidth=0.8)
            if any(abs(m[-1] - q) < 0.012 for q in placed):
                continue  # same value as a label already drawn; the legend still names the line
            placed.append(m[-1])
            ax.annotate(f"{m[-1]:.1%}", (xs[-1], m[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=6.8, color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [f"{x:g}" for x in xs])
        ax.set_xlim(xs[0] / 1.3, xs[-1] * 1.8)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel(r"Perturbation budget $\epsilon$")
        _pct(ax)
    axes[0].set_ylabel("Evasion rate (mean ± std, 5 seeds)")
    axes[0].set_ylim(bottom=0)
    axes[1].legend(loc="upper left")
    _save(fig, out, "fig-defense-curve.png")


def defense_family(summ: dict, out: Path) -> None:
    names = [n for n in DEF_STYLE if n in summ["defenses"]]
    fams = list(summ["defenses"][names[0]]["per_family_pgd_max_eps"])
    order = sorted(fams, key=lambda f: -(summ["defenses"]["none"]["per_family_pgd_max_eps"][f]
                                          ["evasion_rate"]["mean"] or 0) if "none" in names else 0)
    fig, ax = plt.subplots(figsize=(COL, 2.9))
    h = 0.8 / len(names)
    for j, name in enumerate(names):
        label, color, _ = DEF_STYLE[name]
        vals = [summ["defenses"][name]["per_family_pgd_max_eps"][f]["evasion_rate"] for f in order]
        ys = [i + (j - (len(names) - 1) / 2) * h for i in range(len(order))]
        ax.barh(ys, [v["mean"] or 0 for v in vals], height=h * 0.92, color=color, label=label,
                xerr=[v["std"] or 0 for v in vals], error_kw={"elinewidth": 0.7, "ecolor": INK2, "capsize": 1.5},
                edgecolor="white", linewidth=0.6)
    ax.set_yticks(range(len(order)), [FAMILY.get(f, f) for f in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    _pct(ax, "x")
    ax.set_xlabel(f"PGD-20 evasion at $\\epsilon$={summ['epsilons'][-1]:g} (mean ± std)")
    ax.legend(loc="lower right")
    _save(fig, out, "fig-defense-family.png")


def defense_cost(summ: dict, out: Path) -> None:
    names = [n for n in DEF_STYLE if n in summ["defenses"]]
    panels = [("train_seconds", "Training time (min)", 1 / 60), ("peak_train_mb", "Peak memory (MB)", 1),
              ("latency_ms", "Latency (ms/packet)", 1), ("throughput_kpps", "Throughput (Kpkt/s)", 1)]
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 1.8), gridspec_kw={"wspace": 0.45})
    for ax, (key, title, scale) in zip(axes, panels):
        for i, name in enumerate(names):
            label, color, _ = DEF_STYLE[name]
            m, s = _mean(summ["defenses"][name]["cost"][key])
            ax.bar(i, m * scale, yerr=s * scale, color=color, width=0.66, edgecolor="white",
                   error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 2})
            ax.text(i, m * scale + s * scale, f"{m * scale:.3g}", ha="center", va="bottom", fontsize=6.5)
        ax.set_title(title, loc="left", fontsize=7.2, weight="bold")
        ax.set_xticks(range(len(names)), ["None", "Noise", "Adv."])
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.18)
    _save(fig, out, "fig-defense-cost.png")


def robust_check(experiments: Path, out: Path) -> None:
    """Evasion at the largest budget: PGD-20 (untargeted), PGD-100 targeted, transfer from undefended."""
    files = sorted((experiments / "robust_check").glob("seed*.json"))
    if not files:
        print("robust_check results not found: figure skipped")
        return
    rc = [json.loads(f.read_text()) for f in files]
    eps = rc[0]["epsilons"][-1]
    kinds = [("PGD-20, untargeted", BLUE), ("PGD-100, targeted to benign", ORANGE),
             ("Transfer from undefended", "#00b894")]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    w = 0.26
    rng = np.random.default_rng(0)
    for i, name in enumerate(DEF_STYLE):
        per_kind = []
        pgd20 = []
        for r in rc:
            a = json.loads((experiments / "runs" / f"{name}_seed{r['seed']}" / "attacks.json").read_text())
            row = next(x for x in a["attacks"]["pgd"] if x["epsilon"] == eps)
            pgd20.append(row["evasion_rate"])
        per_kind.append(pgd20)
        per_kind.append([next(x for x in r["white_box_targeted"][name] if x["epsilon"] == eps)["evasion_rate"]
                         for r in rc])
        per_kind.append(None if name == "none" else
                        [next(x for x in r["transfer_from_none"][name] if x["epsilon"] == eps)["evasion_rate"]
                         for r in rc])
        for j, vals in enumerate(per_kind):
            x = i + (j - 1) * w
            if vals is None:
                ax.text(x, 0.01, "n/a", ha="center", fontsize=6, color=INK2)
                continue
            ax.bar(x, np.mean(vals), width=w * 0.9, color=kinds[j][1], edgecolor="white", linewidth=0.6,
                   label=kinds[j][0] if i == 1 else None)
            ax.scatter(x + rng.uniform(-w * 0.2, w * 0.2, len(vals)), vals, s=7, color=INK, zorder=3,
                       linewidths=0)
    ax.set_xticks(range(3), [DEF_STYLE[n][0] for n in DEF_STYLE])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(bottom=0)
    _pct(ax)
    ax.set_ylabel(f"Evasion at $\\epsilon$={eps:g}")
    ax.legend(loc="upper right")
    _save(fig, out, "fig-robust-check.png")


def main() -> None:
    p = argparse.ArgumentParser(description="Draw the paper figures from result files.")
    p.add_argument("experiments", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    base = a.experiments / "runs" / "mlp_seed0"
    met = json.loads((base / "metrics.json").read_text())
    atk = json.loads((base / "attacks.json").read_text())
    architecture(a.out)
    perclass_f1(met, a.out)
    attack_curve(atk, a.out)
    attack_family(atk, a.out)
    summ_path = a.experiments / "defense_summary.json"
    if summ_path.exists():
        summ = json.loads(summ_path.read_text())
        defense_curve(summ, a.out)
        defense_family(summ, a.out)
        defense_cost(summ, a.out)
    else:
        print("defense_summary.json not found: defense figures skipped")
    robust_check(a.experiments, a.out)


if __name__ == "__main__":
    main()
