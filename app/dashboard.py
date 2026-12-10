"""Smart-grid NIDS dashboard (Streamlit).

Run from the repository root:

    .venv\\Scripts\\python -m streamlit run app\\dashboard.py

Every number on these pages is read from files the pipeline wrote
(data/processed/*/summary.json, experiments/runs/*/metrics.json, model.pt).
Nothing is simulated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nids.features import FEATURES  # noqa: E402
from nids.labeling import BENIGN, CLASSES  # noqa: E402

LABELED = ROOT / "data" / "processed" / "modbus"
FEATS = ROOT / "data" / "processed" / "features"
RUNS = ROOT / "experiments" / "runs"

# Reference palette (dataviz skill): blue sequential ramp, status colors.
BLUE = "#257de0"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
TEXT2 = "#666666"
NICE = {c: c.replace("_", " ").capitalize() for c in CLASSES}

st.set_page_config(page_title="Smart-Grid NIDS", page_icon="🛡️", layout="wide")


# ---------- data loading ----------
@st.cache_data
def load_json(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def labeled_overview() -> tuple[pd.DataFrame, dict] | None:
    s = load_json(str(LABELED / "summary.json"))
    if not s:
        return None
    rows = []
    for c in s["captures"]:
        for label, n in c["labels"].items():
            rows.append({"scenario": c["scenario"], "label": label, "packets": n})
    return pd.DataFrame(rows), s


def run_names() -> list[str]:
    return sorted(p.parent.name for p in RUNS.glob("*/metrics.json"))


@st.cache_resource
def load_model(run: str):
    from nids.model import load
    return load(RUNS / run / "model.pt")[0]


@st.cache_data
def load_test() -> dict | None:
    p = FEATS / "test.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=False)
    return {"X": d["X"], "y": d["y"], "scenario": d["scenario"], "ts": d["ts"]}


# ---------- small UI helpers ----------
def base_layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13), hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def hbar(df: pd.DataFrame, value: str, label: str, fmt: str, log: bool = False) -> go.Figure:
    df = df.sort_values(value)
    fig = go.Figure(go.Bar(
        x=df[value], y=df[label], orientation="h", marker=dict(color=BLUE, cornerradius=4),
        text=[format(v, fmt) for v in df[value]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>",
    ))
    if log:
        fig.update_xaxes(type="log")
    fig = base_layout(fig, height=40 + 34 * len(df))
    fig.update_layout(margin=dict(r=80))  # room for the outside value labels
    return fig


def missing(what: str, command: str) -> None:
    st.warning(f"{what} not found yet. Build it first:")
    st.code(command, language="powershell")


# ---------- pages ----------
def page_overview() -> None:
    st.title("🛡️ Adversarial Robustness of a Smart-Grid NIDS")
    st.caption("CIS513/613 term project · Group G_C · CIC-Modbus-2023 substation dataset")
    st.markdown(
        "This dashboard follows the project from raw network recordings to an attack-hardened detector. "
        "Each page reads results the pipeline produced; nothing is simulated."
    )
    steps = [
        ("📊 Data", "Packet captures turned into labeled Modbus messages", True),
        ("🐕 Detector", "Neural network that flags attack messages", bool(run_names())),
        ("🥷 Attack Lab", "FGSM / PGD disguises that respect Modbus rules", False),
        ("🛡️ Defense & Results", "Adversarial training and comparison with 2023–2026 papers", False),
    ]
    cols = st.columns(4)
    for col, (name, desc, done) in zip(cols, steps):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(desc)
            st.markdown("✅ Ready" if done else "⏳ Planned")


def page_data() -> None:
    st.title("📊 Data")
    ov = labeled_overview()
    if ov is None:
        missing("Labeled captures", r"python -m nids.build_dataset data\raw\cic-modbus-2023 data\processed\modbus --modbus-only")
        return
    df, s = ov
    attacks = df[df.label != BENIGN]
    c = st.columns(4)
    c[0].metric("Captures", f"{len(s['captures'])}")
    c[1].metric("Modbus messages", f"{df.packets.sum() / 1e6:.1f} M")
    c[2].metric("Attack messages", f"{attacks.packets.sum():,}")
    c[3].metric("Attack windows", f"{s['windows']:,}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Attack messages by type")
        st.caption("Log scale: brute force is about 1,000× more common than the rarest attacks.")
        per = attacks.groupby("label", as_index=False).packets.sum()
        per["Attack"] = per.label.map(NICE)
        st.plotly_chart(hbar(per, "packets", "Attack", ",", log=True), use_container_width=True)
    with right:
        st.subheader("By scenario")
        tab = df.assign(kind=np.where(df.label == BENIGN, "Normal", "Attack")) \
                .pivot_table(index="scenario", columns="kind", values="packets", aggfunc="sum", fill_value=0)
        tab["Attack share"] = (tab.get("Attack", 0) / tab.sum(axis=1)).map("{:.1%}".format)
        st.dataframe(tab.style.format({"Attack": "{:,}", "Normal": "{:,}"}), use_container_width=True)
        st.info(
            "**Labels come from the attackers' own logs**, matched to packets by time, target and "
            "transaction ID (median offset 0.000 s). Compromised-SCADA traffic from 2023-03-21 is "
            "excluded from modelling because that day's log lost its timestamps."
        )

    fs = load_json(str(FEATS / "summary.json"))
    if fs:
        st.subheader("Model data: time-based split")
        st.caption("First 70 % of each scenario's timeline trains the model, the next 15 % validates, "
                   "the last 15 % tests. No random split, so copies of a packet never leak across sides.")
        counts = pd.DataFrame(fs["counts"]).T.reindex(columns=["train", "val", "test"])
        counts.index = counts.index.map(lambda x: NICE.get(x, x))
        st.dataframe(counts.style.format("{:,}"), use_container_width=True)


def page_detector() -> None:
    st.title("🐕 Detector")
    runs = run_names()
    if not runs:
        missing("A trained model", r"python -m nids.train data\processed\features experiments\runs\mlp_seed0")
        return
    run = st.selectbox("Training run", runs, index=len(runs) - 1)
    m = load_json(str(RUNS / run / "metrics.json"))
    t, cost = m["test"], m["cost"]

    st.caption("Scores on the **test** period: the last 15 % of time, never seen during training.")
    c = st.columns(5)
    c[0].metric("Attacks caught (recall)", f"{t['detection']['recall']:.1%}")
    c[1].metric("False-alarm rate", f"{t['detection']['false_positive_rate']:.2%}")
    c[2].metric("Detection F1", f"{t['detection']['f1']:.3f}")
    c[3].metric("Macro-F1 (10 classes)", f"{t['macro_f1']:.3f}")
    c[4].metric("Latency / packet", f"{cost['latency_ms_single']:.2f} ms")
    st.caption(f"{cost['params']:,} parameters · {cost['model_kb']} KB · "
               f"{cost['throughput_kpps_batched']:.0f} K packets/s batched · trained in "
               f"{cost['train_seconds'] / 60:.1f} min on CPU · best epoch {cost['best_epoch']}")

    left, right = st.columns(2)
    with left:
        st.subheader("F1 per class")
        labels = t["confusion_matrix"]["labels"]
        pc = pd.DataFrame([{"Class": NICE[k], "F1": t["per_class"][k]["f1-score"],
                            "n": int(t["per_class"][k]["support"])} for k in labels])
        st.plotly_chart(hbar(pc, "F1", "Class", ".2f"), use_container_width=True)
        weak = pc[pc.F1 < 0.6]
        if len(weak):
            st.warning("Weak classes: " + ", ".join(f"{r.Class} ({r.F1:.2f}, n={r.n})" for r in weak.itertuples())
                       + ". False data injection hides inside reply values, which are not parsed yet.")
    with right:
        st.subheader("Confusion matrix")
        st.caption("Rows are the true class, columns the prediction; each row shows percent of that class.")
        cm = np.array(t["confusion_matrix"]["matrix"], dtype=float)
        pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
        names = [NICE[k] for k in labels]
        fig = go.Figure(go.Heatmap(
            z=pct, x=names, y=names, colorscale=[[i / 6, c] for i, c in enumerate(SEQ_BLUE)],
            zmin=0, zmax=100, customdata=cm.astype(int), xgap=2, ygap=2,
            colorbar=dict(title="% of row", ticksuffix="%"),
            hovertemplate="true %{y}<br>predicted %{x}<br>%{z:.1f}% (%{customdata:,} packets)<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        fig = base_layout(fig, 500)
        fig.update_xaxes(tickangle=-40, showgrid=False)
        fig.update_layout(margin=dict(b=120))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Training convergence")
    h = pd.DataFrame(m["history"])
    fig = go.Figure(go.Scatter(x=h.epoch, y=h.val_macro_f1, mode="lines+markers",
                               line=dict(color=BLUE, width=2), marker=dict(size=8),
                               hovertemplate="epoch %{x}<br>validation macro-F1 %{y:.3f}<extra></extra>"))
    fig.add_vline(x=cost["best_epoch"], line_dash="dot", line_color=TEXT2,
                  annotation_text="kept (best)", annotation_position="top left")
    fig.update_xaxes(title="Epoch", dtick=1)
    fig.update_yaxes(title="Validation macro-F1", showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(base_layout(fig, 280), use_container_width=True)

    live_demo(run)


def live_demo(run: str) -> None:
    st.subheader("Try it: classify a real test packet")
    data = load_test()
    if data is None:
        return
    import torch
    model = load_model(run)
    present = sorted(set(data["y"].tolist()))
    choice = st.selectbox("Pick a true class", [NICE[CLASSES[i]] for i in present])
    cls = CLASSES.index(next(k for k, v in NICE.items() if v == choice))
    pool = np.flatnonzero(data["y"] == cls)
    if "demo_seed" not in st.session_state:
        st.session_state.demo_seed = 0
    if st.button("🎲 Another packet"):
        st.session_state.demo_seed += 1
    i = pool[np.random.default_rng(st.session_state.demo_seed).integers(len(pool))]
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(data["X"][i:i + 1])), 1).numpy()[0]
    pred = int(prob.argmax())
    ok = pred == cls
    is_attack = pred != CLASSES.index(BENIGN)
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f"**True class:** {NICE[CLASSES[cls]]}")
        st.markdown(f"**Model says:** {'🚨' if is_attack else '✅'} {NICE[CLASSES[pred]]} ({prob[pred]:.1%})")
        st.markdown("✔️ Correct" if ok else "❌ Wrong")
        st.caption(f"Scenario: {data['scenario'][i]} · time {pd.to_datetime(data['ts'][i], unit='s')} UTC")
    with b:
        top = pd.DataFrame({"Class": [NICE[c] for c in CLASSES], "Probability": prob}).nlargest(4, "Probability")
        st.plotly_chart(hbar(top, "Probability", "Class", ".1%"), use_container_width=True)
    with st.expander("Packet features the model saw"):
        x = pd.Series(data["X"][i], index=FEATURES)
        show = x[[f for f in FEATURES if not (f.startswith(("fc_", "flag_")) and x[f] == 0)]]
        st.dataframe(show.rename("value").to_frame().T, use_container_width=True)


def page_planned(title: str, bullets: list[str], when: str) -> None:
    st.title(title)
    st.info(f"⏳ Planned for {when}. This page will show real results once the code behind it exists.")
    st.markdown("\n".join(f"- {b}" for b in bullets))


pages = [
    st.Page(page_overview, title="Overview", icon="🏠", default=True),
    st.Page(page_data, title="Data", icon="📊", url_path="data"),
    st.Page(page_detector, title="Detector", icon="🐕", url_path="detector"),
    st.Page(lambda: page_planned("🥷 Attack Lab", [
        "Pick FGSM, PGD or a Wasserstein-style attack and a perturbation budget (ε, L0/L2).",
        "See the evasion rate: how many attack packets the detector now calls normal.",
        "Before/after view of each disguised packet, with a ✅/❌ Modbus-compliance check.",
    ], "weeks 3–4"), title="Attack Lab", icon="🥷", url_path="attack-lab"),
    st.Page(lambda: page_planned("🛡️ Defense & Results", [
        "Adversarially trained model vs. baselines: no defense (2023) and noise injection (2024).",
        "Comparison matrix against two 2023–2026 papers: F1, latency, throughput, memory, convergence.",
        "Mean ± standard deviation over 5 runs.",
    ], "weeks 5–6"), title="Defense & Results", icon="🛡️", url_path="defense"),
]
st.navigation(pages).run()
