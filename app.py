"""
app.py
------
Streamlit HITL demo app.

Run with:  streamlit run app.py

Tabs
----
1. HITL Loop        – Active-learning round: review uncertain samples, confirm/fix labels, retrain.
2. Comparison       – Side-by-side learning curves: HITL (uncertainty) vs Baseline (random).
3. Label History    – Every label correction the human made.
4. About            – Explanation of what HITL is and how this demo works.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data import load_dataset, get_splits
from src.active_learning import HITLSession
from src.baseline import BaselineSession

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HITL Demo – SMS Spam Classifier",
    page_icon="🤖",
    layout="wide",
)

CANDIDATES_PER_ROUND = 8   # how many uncertain samples are shown per round
BASELINE_ROUNDS      = 60  # how many random-sampling rounds to pre-simulate


# ── cached data loading ───────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading dataset…")
def get_data(seed_size: int):
    df = load_dataset()
    seed_idx, unlabeled_idx, test_idx = get_splits(df, seed_size=seed_size)
    return df, seed_idx, unlabeled_idx, test_idx


# ── session initialisation ────────────────────────────────────────────────────

def init_sessions(seed_size: int, noise: float = 0.0):
    df, seed_idx, unlabeled_idx, test_idx = get_data(seed_size)

    if "hitl" not in st.session_state:
        st.session_state.hitl = HITLSession(df, seed_idx, unlabeled_idx, test_idx)

    if "baseline" not in st.session_state or st.session_state.get("baseline_noise") != noise:
        bl = BaselineSession(df, seed_idx, list(unlabeled_idx), test_idx, noise=noise)
        bl.run_full_simulation(k_per_round=CANDIDATES_PER_ROUND, max_rounds=BASELINE_ROUNDS)
        st.session_state.baseline = bl
        st.session_state.baseline_noise = noise

    return df, seed_idx, unlabeled_idx, test_idx


# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Settings")
    seed_size = st.slider("Initial labeled seed size", 20, 200, 50, step=10)

    st.divider()

    # ── noise slider ──────────────────────────────────────────────────────────
    st.markdown("### 🎲 Baseline label noise")
    st.caption(
        "Simulates a real-world annotator who makes mistakes. "
        "The baseline randomly flips this % of labels. "
    )
    noise_pct = st.slider("Baseline annotator error rate", 0, 50, 30, step=5,
                          format="%d%%")
    noise = noise_pct / 100.0
    if noise_pct > 0:
        st.warning(f"⚠️ Baseline annotator gets **{noise_pct}% of labels wrong** — simulating a rushed/careless labeler.")
    else:
        st.info("ℹ️ No noise — baseline uses perfect labels. Try 20–30% for a realistic comparison.")

    st.divider()

    # ── reviewer accuracy slider ──────────────────────────────────────────────
    st.markdown("### 🧑‍⚖️ HITL reviewer accuracy")
    st.caption(
        "Even a careful human reviewer makes mistakes on ambiguous messages. "
        "Set below 100% to simulate an imperfect HITL reviewer."
    )
    reviewer_accuracy_pct = st.slider("HITL reviewer accuracy", 50, 100, 100, step=5,
                                      format="%d%%")
    reviewer_noise = 1.0 - (reviewer_accuracy_pct / 100.0)
    if reviewer_noise > 0:
        st.warning(
            f"⚠️ HITL reviewer gets **{100 - reviewer_accuracy_pct}% of labels wrong** — "
            f"simulating an expert who still struggles with borderline cases."
        )
    else:
        st.success("✅ HITL reviewer is perfect (100% accurate). Lower this to see how reviewer errors affect HITL.")

    st.divider()

    if st.button("🔄 Reset everything", type="secondary"):
        for key in ["hitl", "baseline", "baseline_noise"]:
            st.session_state.pop(key, None)
        st.cache_data.clear()
        st.rerun()

    st.divider()

    # ── auto-simulate ─────────────────────────────────────────────────────────
    st.markdown("### ⚡ Auto-simulate HITL rounds")
    st.caption(
        "Fast-forward the HITL loop. The reviewer accuracy above controls "
        "how often the simulated human gets the label right."
    )
    n_auto_rounds = st.slider("Rounds to simulate", 5, 60, 20, step=5)

    if st.button("▶️ Run auto-simulation", type="primary"):
        st.session_state["auto_simulate"] = n_auto_rounds
        st.session_state["auto_reviewer_noise"] = reviewer_noise
        st.rerun()

    st.divider()
    st.markdown(
        "**HITL** = Human-In-The-Loop  \n"
        "The model selects uncertain samples for human review.  \n\n"
        "**Baseline** = random sampling **with label noise** (careless annotator).  \n"
        "**HITL reviewer** = careful but not necessarily perfect."
    )

df, seed_idx, unlabeled_idx, test_idx = init_sessions(seed_size, noise=noise)
hitl: HITLSession         = st.session_state.hitl
baseline: BaselineSession = st.session_state.baseline

# ── handle auto-simulate request ──────────────────────────────────────────────
if "auto_simulate" in st.session_state:
    n_rounds = st.session_state.pop("auto_simulate")
    sim_reviewer_noise = st.session_state.pop("auto_reviewer_noise", 0.0)
    rng_sim = np.random.default_rng(99)
    completed = 0
    progress = st.sidebar.progress(0, text="Simulating…")
    for r in range(n_rounds):
        cands = hitl.get_candidates(k=CANDIDATES_PER_ROUND)
        if not cands:
            break
        auto_labels = {}
        for idx in cands:
            true = int(df.loc[idx, "label"])
            # reviewer may get it wrong on ambiguous cases
            if sim_reviewer_noise > 0.0 and rng_sim.random() < sim_reviewer_noise:
                auto_labels[idx] = 1 - true   # wrong label
            else:
                auto_labels[idx] = true        # correct label
        hitl.submit_labels(auto_labels)
        completed += 1
        progress.progress((r + 1) / n_rounds, text=f"Round {r+1}/{n_rounds}…")
    progress.empty()
    st.sidebar.success(f"✅ Simulated {completed} rounds — {hitl.n_labeled()} samples labeled total.")
    st.rerun()
    st.sidebar.success(f"✅ Simulated {completed} rounds — {hitl.n_labeled()} samples labeled total.")
    st.rerun()


# ── tabs ──────────────────────────────────────────────────────────────────────

tab_hitl, tab_compare, tab_history, tab_about = st.tabs(
    ["🧑‍💻 HITL Loop", "📊 Comparison", "📋 Label History", "ℹ️ About"]
)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – HITL LOOP
# ══════════════════════════════════════════════════════════════════════════════

with tab_hitl:
    st.header("Active-Learning Round")

    m = hitl.current_metrics()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Labeled so far",  hitl.n_labeled())
    c2.metric("Remaining pool",  len(hitl.unlabeled_idx))
    c3.metric("Accuracy",        f"{m.get('accuracy', 0):.2%}")
    c4.metric("F1 score",        f"{m.get('f1', 0):.2%}")
    c5.metric("Corrections made", len(hitl.label_changes))

    st.divider()

    # ── candidate display ─────────────────────────────────────────────────────

    if "candidates" not in st.session_state or st.button("🎯 Get next uncertain samples"):
        st.session_state.candidates = hitl.get_candidates(k=CANDIDATES_PER_ROUND)
        st.session_state.pending_labels = {}

    candidates = st.session_state.get("candidates", [])

    if not candidates:
        st.success("🎉 All samples have been labeled! Check the Comparison tab.")
    else:
        st.subheader(f"Label these {len(candidates)} samples")
        st.caption(
            "These are the messages the model is MOST confused about. "
            "Your label helps it learn faster than random sampling would."
        )

        pending = st.session_state.get("pending_labels", {})

        for idx in candidates:
            text       = df.loc[idx, "text"]
            true_label = int(df.loc[idx, "label"])
            probs      = hitl.clf.predict_proba([text])[0]
            confidence = float(np.max(probs))
            predicted  = int(np.argmax(probs))

            label_names = {0: "Ham ✉️", 1: "Spam 🚫"}
            color       = "🔴" if predicted == 1 else "🟢"

            with st.container(border=True):
                col_text, col_label = st.columns([7, 3])
                with col_text:
                    st.markdown(f"**Message #{idx}**")
                    st.write(text)
                    st.caption(
                        f"{color} Model predicts: **{label_names[predicted]}**  "
                        f"| Confidence: **{confidence:.1%}**  "
                        f"| Uncertainty: **{1-confidence:.1%}**"
                    )
                with col_label:
                    chosen = st.radio(
                        "Your label",
                        options=[0, 1],
                        format_func=lambda x: label_names[x],
                        index=true_label,           # pre-fill with ground truth
                        key=f"radio_{idx}",
                        horizontal=True,
                    )
                    pending[idx] = chosen

        st.session_state.pending_labels = pending

        if st.button("✅ Submit labels & retrain", type="primary"):
            hitl.submit_labels(pending)
            st.session_state.pop("candidates", None)
            st.session_state.pop("pending_labels", None)
            st.rerun()

    # ── mini learning curve ───────────────────────────────────────────────────

    if len(hitl.history) > 1:
        st.divider()
        st.subheader("HITL learning curve (so far)")
        hdf = hitl.history_df()
        max_labeled = int(hdf["n_labeled"].max())
        # Trim baseline to same x range so comparison is fair
        bdf_mini = baseline.history_df()
        bdf_mini = bdf_mini[bdf_mini["n_labeled"] <= max_labeled]
        fig = go.Figure()
        # HITL curves
        fig.add_trace(go.Scatter(
            x=hdf["n_labeled"], y=hdf["f1"],
            mode="lines+markers", name="HITL — F1 (uncertainty sampling)",
            line=dict(color="#00b4d8", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=hdf["n_labeled"], y=hdf["accuracy"],
            mode="lines+markers", name="HITL — Accuracy (uncertainty sampling)",
            line=dict(color="#00b4d8", width=2, dash="dot"),
        ))
        # Baseline curves trimmed to the same range
        fig.add_trace(go.Scatter(
            x=bdf_mini["n_labeled"], y=bdf_mini["f1"],
            mode="lines", name="Baseline — F1 (random sampling)",
            line=dict(color="#e63946", width=2),
            opacity=0.6,
        ))
        fig.add_trace(go.Scatter(
            x=bdf_mini["n_labeled"], y=bdf_mini["accuracy"],
            mode="lines", name="Baseline — Accuracy (random sampling)",
            line=dict(color="#e63946", width=2, dash="dot"),
            opacity=0.6,
        ))
        fig.update_layout(
            xaxis_title="Number of labeled samples",
            yaxis_title="Score (0–1)",
            yaxis=dict(range=[0, 1]),
            xaxis=dict(range=[0, max_labeled + 10]),
            legend=dict(orientation="h", y=-0.3, font=dict(size=11)),
            margin=dict(t=10, b=80),
            height=340,
        )
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

with tab_compare:
    st.header("HITL vs Baseline (Random Sampling)")
    if noise > 0 or reviewer_noise > 0:
        st.caption(
            f"🔵 **HITL** — uncertainty sampling, reviewer accuracy: **{reviewer_accuracy_pct}%** "
            f"({'perfect' if reviewer_noise == 0 else f'{100-reviewer_accuracy_pct}% of labels wrong'}).  \n"
            f"🔴 **Baseline** — random sampling, annotator error rate: **{noise_pct}%** "
            f"({'perfect' if noise == 0 else f'{noise_pct}% of labels wrong'}).  \n"
            "Both start from the same labeled seed."
        )
    else:
        st.caption(
            "Both methods start from the **same labeled seed**. "
            "HITL picks the most uncertain examples; Baseline picks randomly. "
            "👈 Try setting noise sliders for a more realistic comparison."
        )

    hdf = hitl.history_df()
    bdf = baseline.history_df()
    # Always trim baseline to same x range as current HITL progress
    max_labeled = int(hdf["n_labeled"].max()) if len(hdf) > 0 else 0
    bdf = bdf[bdf["n_labeled"] <= max_labeled]

    if len(hdf) < 2:
        st.info("Complete at least one HITL labeling round to see the comparison.")
    else:
        # ── F1 comparison ────────────────────────────────────────────────────
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=("F1 Score  (higher = better spam detector)",
                                            "Accuracy  (higher = fewer mistakes)"),
                            shared_yaxes=True)

        # F1
        fig.add_trace(go.Scatter(
            x=hdf["n_labeled"], y=hdf["f1"],
            name="🔵 HITL — uncertainty sampling", mode="lines+markers",
            line=dict(color="#00b4d8", width=3),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=bdf["n_labeled"], y=bdf["f1"],
            name="🔴 Baseline — random sampling", mode="lines+markers",
            line=dict(color="#e63946", width=3, dash="dash"),
        ), row=1, col=1)

        # Accuracy
        fig.add_trace(go.Scatter(
            x=hdf["n_labeled"], y=hdf["accuracy"],
            name="🔵 HITL — uncertainty sampling", mode="lines+markers",
            line=dict(color="#00b4d8", width=3),
            showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=bdf["n_labeled"], y=bdf["accuracy"],
            name="🔴 Baseline — random sampling", mode="lines+markers",
            line=dict(color="#e63946", width=3, dash="dash"),
            showlegend=False,
        ), row=1, col=2)

        fig.update_yaxes(range=[0, 1])
        fig.update_xaxes(title_text="Number of labeled samples",
                         range=[0, max_labeled + 10])
        fig.update_layout(
            legend=dict(orientation="h", y=-0.18, font=dict(size=12)),
            height=420,
            margin=dict(t=40, b=60),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── summary table ────────────────────────────────────────────────────
        st.subheader("Summary at each round")
        col_h, col_b = st.columns(2)
        with col_h:
            st.markdown("**HITL (active learning)**")
            st.dataframe(
                hdf[["n_labeled", "accuracy", "f1", "precision", "recall"]]
                .rename(columns={"n_labeled": "Labeled", "accuracy": "Accuracy",
                                  "f1": "F1", "precision": "Precision", "recall": "Recall"}),
                use_container_width=True,
                hide_index=True,
            )
        with col_b:
            st.markdown("**Baseline (random sampling)**")
            st.dataframe(
                bdf[["n_labeled", "accuracy", "f1", "precision", "recall"]]
                .rename(columns={"n_labeled": "Labeled", "accuracy": "Accuracy",
                                  "f1": "F1", "precision": "Precision", "recall": "Recall"}),
                use_container_width=True,
                hide_index=True,
            )

        # ── key insight callout ───────────────────────────────────────────────
        hitl_f1_last    = hdf["f1"].iloc[-1]
        baseline_f1_now = np.interp(
            hdf["n_labeled"].iloc[-1],
            bdf["n_labeled"].values,
            bdf["f1"].values,
        )
        delta = hitl_f1_last - baseline_f1_now
        if delta > 0:
            st.success(
                f"✅ With **{hdf['n_labeled'].iloc[-1]}** labeled samples, "
                f"HITL achieves F1 = **{hitl_f1_last:.2%}** "
                f"vs Baseline F1 = **{baseline_f1_now:.2%}** "
                f"— a **+{delta:.2%}** gain from smarter label selection."
            )
        else:
            st.info(
                f"Label more HITL rounds — the advantage grows as more samples are labeled."
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – LABEL HISTORY
# ══════════════════════════════════════════════════════════════════════════════

with tab_history:
    st.header("Human Label Corrections")
    st.caption(
        "Every time you changed the pre-filled label during a HITL round, "
        "it is recorded here. These corrections show where the model's training "
        "data was noisy or ambiguous."
    )

    changes = hitl.label_changes
    if not changes:
        st.info("No label corrections yet. Come back after completing a few HITL rounds.")
    else:
        label_names = {0: "Ham ✉️", 1: "Spam 🚫"}
        rows = []
        for idx, old, new in changes:
            rows.append({
                "Row #":     idx,
                "Text":      df.loc[idx, "text"][:120] + ("…" if len(df.loc[idx, "text"]) > 120 else ""),
                "Was":       label_names[old],
                "Corrected to": label_names[new],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("All confirmed HITL labels")
    all_labeled = pd.DataFrame([
        {"Row #": i, "Label": label_names[l], "Text": df.loc[i, "text"][:80]}
        for i, l in hitl.labels.items()
    ])
    st.dataframe(all_labeled, use_container_width=True, hide_index=True, height=350)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – ABOUT
# ══════════════════════════════════════════════════════════════════════════════

with tab_about:
    st.header("What is Human-in-the-Loop (HITL)?")
    st.markdown("""
HITL is a machine learning paradigm where **humans are involved in the model's
training process** — not just at the start (labeling all data upfront), but
**continuously**, guiding what the model learns next.

---

### Why does it matter?

Labeling ALL data is expensive. HITL asks humans to label only the **most
informative** examples — those the model is most uncertain about.

| Approach | Label selection | Human effort | Result |
|---|---|---|---|
| **Baseline (no HITL)** | Random | Labels wasted on easy examples | Slow improvement |
| **HITL (active learning)** | Uncertainty sampling | Labels focused on hard cases | Fast improvement |

---

### How this demo works

1. **Seed**: Both methods start with the same {seed} labeled examples.
2. **Round**: HITL picks the `{k}` most uncertain messages; Baseline picks `{k}` random ones.
3. **Label**: You (the human) confirm or correct the HITL labels.
4. **Retrain**: The model is retrained on all confirmed labels.
5. **Compare**: The F1 / Accuracy curves show who learns faster.

---

### Uncertainty sampling

The model outputs a confidence score for each unlabeled message:

$$
\\text{{uncertainty}}(x) = 1 - \\max_{{c}} P(y=c \\mid x)
$$

The higher the score, the more useful a human label is.

---

### Dataset
**SMS Spam Collection** — 5,574 English SMS messages labeled `ham` (legitimate)
or `spam`.  
Source: UCI ML Repository / Kaggle.
""".format(seed=seed_size, k=CANDIDATES_PER_ROUND))
