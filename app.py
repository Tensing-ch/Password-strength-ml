"""Streamlit Dashboard for Project #74:
Password Strength Classification and Breach-Risk Estimation Using Machine Learning.
"""

from __future__ import annotations

import html
import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analyzer import PasswordAnalysis, analyze_password, load_artifacts
from src.features import FEATURE_LABELS
from src.security import generate_passphrase, generate_random_password, mask_password

st.set_page_config(
    page_title="PassGuard ML — Strength & Breach-Risk Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Palette & Custom Styling ----------
STRENGTH_COLORS = {
    "Weak": "#dc2626",
    "Medium": "#d97706",
    "Strong": "#059669",
}
RISK_COLORS = {
    "Low": "#059669",
    "Moderate": "#d97706",
    "High": "#ea580c",
    "Critical": "#dc2626",
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0f172a 0%, #1e293b 55%, #312e81 100%);
        color: #f8fafc;
        border-radius: 16px;
        padding: 1.55rem 1.9rem;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
    }
    .hero-kicker {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #c7d2fe;
        background: rgba(99, 102, 241, 0.26);
        border: 1px solid rgba(165, 180, 252, 0.35);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.45rem 0;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin: 0;
        line-height: 1.5;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 800;
        line-height: 1.15;
        color: #0f172a;
        margin-bottom: 0.25rem;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #64748b;
    }
    .pill-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.4rem;
    }
    .pill {
        display: inline-block;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
        background: #eef2ff;
        color: #3730a3;
        border: 1px solid #c7d2fe;
    }
    .pill-bad {
        background: #fef2f2;
        color: #b91c1c;
        border-color: #fecaca;
    }
    .pill-good {
        background: #ecfdf5;
        color: #047857;
        border-color: #a7f3d0;
    }
    .crack-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #4f46e5;
        border-radius: 10px;
        padding: 0.78rem 1rem;
        margin-bottom: 0.6rem;
    }
    .crack-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: #1e293b;
    }
    .crack-time {
        font-size: 1.15rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0.1rem 0;
    }
    .crack-desc {
        font-size: 0.76rem;
        color: #64748b;
    }
    .signal-row {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.68rem 0.9rem;
        margin-bottom: 0.5rem;
        font-size: 0.88rem;
    }
    .signal-pos { border-left: 4px solid #059669; }
    .signal-warn { border-left: 4px solid #d97706; }
    .signal-neg { border-left: 4px solid #dc2626; }
    .privacy-note {
        font-size: 0.79rem;
        color: #475569;
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.58rem 0.85rem;
        margin-top: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained ML models...")
def get_loaded_artifacts():
    return load_artifacts()


def _render_kpi(label: str, value: str, sub: str, accent_color: str = "#0f172a") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value" style="color:{accent_color};">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        f'</div>'
    )


def _score_gauge(score: int) -> go.Figure:
    color = "#dc2626" if score < 40 else ("#d97706" if score < 70 else "#059669")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 30, "color": "#0f172a"}},
            title={"text": "Unified Security Score", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "#ffffff",
                "borderwidth": 1,
                "bordercolor": "#e2e8f0",
                "steps": [
                    {"range": [0, 40], "color": "#fee2e2"},
                    {"range": [40, 70], "color": "#fef3c7"},
                    {"range": [70, 100], "color": "#d1fae5"},
                ],
            },
        )
    )
    fig.update_layout(height=245, margin=dict(l=24, r=24, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def _strength_prob_chart(probs: dict[str, float]) -> go.Figure:
    labels = ["Weak", "Medium", "Strong"]
    vals = [probs[k] * 100.0 for k in labels]
    colors = [STRENGTH_COLORS[k] for k in labels]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in vals],
            textposition="auto",
        )
    )
    fig.update_layout(
        title=dict(text="ML Strength Class Probabilities", font=dict(size=13, color="#334155")),
        xaxis=dict(range=[0, 105], title="Probability (%)", gridcolor="#e2e8f0"),
        yaxis=dict(autorange="reversed"),
        height=190,
        margin=dict(l=16, r=20, t=36, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _render_analysis_view(analysis: PasswordAnalysis) -> None:
    s_color = STRENGTH_COLORS[analysis.strength_label]
    r_color = RISK_COLORS[analysis.breach_risk_tier]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            _render_kpi(
                "Password Strength",
                analysis.strength_label,
                f"Length: {analysis.password_length} chars · {int(analysis.features['char_classes_count'])}/4 classes",
                s_color,
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _render_kpi(
                "Security Score",
                f"{analysis.security_score} / 100",
                "Blends ML strength + breach risk",
                s_color,
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _render_kpi(
                "Breach Risk Tier",
                f"{analysis.breach_risk_tier} ({analysis.combined_breach_risk_pct:.0f}%)",
                f"Raw ML risk: {analysis.ml_breach_probability * 100:.1f}%",
                r_color,
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            _render_kpi(
                "Effective Entropy",
                f"{analysis.effective_entropy_bits:.1f} bits",
                f"Naive pool: {analysis.pool_entropy_bits:.1f} bits",
                "#334155",
            ),
            unsafe_allow_html=True,
        )

    if analysis.override_note:
        st.error(f"**Safety Guardrail Triggered:** {analysis.override_note}", icon="🚨")
    elif analysis.hibp_result and analysis.hibp_result.checked and not analysis.hibp_result.pwned:
        st.success(
            f"Live HIBP k-anonymity check complete (prefix `{analysis.hibp_result.prefix_sent}` only): "
            "not found in known public breaches.",
            icon="✅",
        )
    elif analysis.hibp_result and analysis.hibp_result.error:
        st.warning(
            f"Live HIBP check unavailable — showing offline ML & dictionary estimation. ({analysis.hibp_result.error})",
            icon="⚠️",
        )

    st.write("")
    left, right = st.columns([1.05, 1.0], gap="large")

    with left:
        st.plotly_chart(_score_gauge(analysis.security_score), width="stretch")
        st.plotly_chart(_strength_prob_chart(analysis.strength_probabilities), width="stretch")

        st.markdown("**Detected Structural & Risk Patterns**")
        if analysis.patterns_detected:
            pills = []
            good_tags = {"Multi-word Passphrase", "High-Entropy Random"}
            for tag in analysis.patterns_detected:
                cls = "pill pill-good" if tag in good_tags else "pill pill-bad"
                pills.append(f'<span class="{cls}">{html.escape(tag)}</span>')
            st.markdown(f'<div class="pill-wrap">{"".join(pills)}</div>', unsafe_allow_html=True)
        else:
            st.caption("No high-risk patterns flagged.")

    with right:
        st.markdown("**Estimated Crack Time (Effective Entropy Model)**")
        st.caption(
            "Heuristic attacker throughput estimates based on pattern-discounted effective entropy — "
            "distinct from the ML classifier."
        )
        for ct in analysis.crack_times:
            accent = "#dc2626" if ct.seconds < 86_400 else ("#d97706" if ct.seconds < 31_557_600 else "#059669")
            st.markdown(
                f'<div class="crack-card" style="border-left-color:{accent};">'
                f'<div class="crack-title">{html.escape(ct.scenario)} · '
                f'<span style="font-weight:500;color:#64748b;">{ct.guesses_per_second:,.0f} guesses/sec</span></div>'
                f'<div class="crack-time" style="color:{accent};">{html.escape(ct.human_readable)}</div>'
                f'<div class="crack-desc">{html.escape(ct.description)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("**Offline Breach List Check**")
        if analysis.offline_breach.exact_match:
            st.error(f"Exact match found (`{analysis.offline_breach.matched_token}`).")
        elif analysis.offline_breach.normalized_match:
            st.warning(analysis.offline_breach.similarity_reason or "Normalized match to common breached word.")
        else:
            st.success("No exact or normalized match in the bundled common-breach list.")

    st.divider()
    sig_col, sug_col = st.columns([1.2, 1.0], gap="large")
    with sig_col:
        st.markdown("#### Why this score? (Key Security Signals)")
        for sig in analysis.signals:
            css = "signal-pos" if sig.impact == "positive" else ("signal-warn" if sig.impact == "warning" else "signal-neg")
            icon = "✅" if sig.impact == "positive" else ("⚠️" if sig.impact == "warning" else "⛔")
            st.markdown(
                f'<div class="signal-row {css}"><strong>{icon} {html.escape(sig.title)}</strong><br>'
                f'<span style="color:#475569;">{html.escape(sig.detail)}</span></div>',
                unsafe_allow_html=True,
            )

    with sug_col:
        st.markdown("#### Actionable Recommendations")
        for idx, tip in enumerate(analysis.suggestions, start=1):
            st.markdown(f"**{idx}.** {tip}")
        if analysis.detected_words:
            st.caption(f"Dictionary tokens matched (de-leeted): `{', '.join(analysis.detected_words[:6])}`")

    with st.expander("Inspect all 38 extracted ML features"):
        feat_rows = [
            {
                "Feature Key": k,
                "Description": FEATURE_LABELS.get(k, k),
                "Value": round(v, 4),
            }
            for k, v in analysis.features.items()
        ]
        st.dataframe(pd.DataFrame(feat_rows), hide_index=True, width="stretch")


# ---------- Verify artifacts ----------
try:
    _, _, metrics = get_loaded_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run `.venv/bin/python -m src.train` from the project directory to train and save the models.")
    st.stop()

# ---------- Hero Header ----------
best_s = metrics.get("strength", {}).get("best_model", "ML Classifier")
best_b = metrics.get("breach", {}).get("best_model", "ML Risk Estimator") if metrics.get("breach") else "Unavailable"
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-kicker">Cybersecurity / Machine Learning</div>
        <h1 class="hero-title">🛡️ PassGuard ML — Password Strength &amp; Breach-Risk Estimator</h1>
        <p class="hero-subtitle">
            Dual-task <strong>scikit-learn</strong> pipeline combining 38 lexical/entropy features and character n-gram TF-IDF.
            Active models: <strong>{html.escape(best_s)}</strong> (Strength) · <strong>{html.escape(best_b)}</strong> (Breach Risk).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_analyze, tab_gen, tab_batch, tab_eval, tab_about = st.tabs([
    "🔍 Password Analyzer",
    "🔐 Password Generator",
    "📂 Batch Audit",
    "📊 Model Evaluation",
    "ℹ️ Methodology & Ethics",
])

# ==================== TAB 1: ANALYZER ====================
with tab_analyze:
    if "analyzer_input" not in st.session_state:
        st.session_state["analyzer_input"] = ""

    def _set_demo(sample: str) -> None:
        st.session_state["analyzer_input"] = sample

    st.markdown("**Try quick demo examples** (illustrating deceptive patterns vs NIST-aligned passphrases):")
    demo_cols = st.columns(6)
    demos = [
        ("123456", "Weak PIN"),
        ("p@ssw0rd!", "Leet Breach"),
        ("Sunshine2025!", "Deceptive"),
        ("k9$mP2xQ", "Short Rand"),
        ("copper-lantern-river-maple", "Passphrase"),
        ("X7!vQ9#mR2$kL8@w", "Strong Rand"),
    ]
    for col, (sample, caption) in zip(demo_cols, demos):
        col.button(
            caption,
            key=f"demo_{caption}",
            on_click=_set_demo,
            args=(sample,),
            width="stretch",
            help=f"Test example: {sample}",
        )

    inp_col, opt_col = st.columns([2.2, 1.0])
    with inp_col:
        show_pw = st.session_state.get("show_pw_toggle", False)
        pw_input = st.text_input(
            "Enter a password to evaluate",
            key="analyzer_input",
            type="default" if show_pw else "password",
            placeholder="Type or click a demo button above...",
        )
    with opt_col:
        st.write("")
        st.checkbox("Show password", key="show_pw_toggle")
        enable_hibp = st.checkbox(
            "Live HIBP k-anonymity check",
            value=False,
            help="Hashes locally with SHA-1 and sends ONLY the first 5 hex characters to api.pwnedpasswords.com.",
        )

    st.markdown(
        '<div class="privacy-note">🔒 <strong>Privacy Guarantee:</strong> Analysis runs locally in memory. '
        'No password is ever saved, logged, or transmitted. The optional HIBP lookup uses k-anonymity '
        '(only a 5-character SHA-1 prefix leaves your device).</div>',
        unsafe_allow_html=True,
    )

    if pw_input:
        st.write("")
        result = analyze_password(pw_input, check_hibp=enable_hibp)
        _render_analysis_view(result)
    else:
        st.info("Type a password above or click any demo button (try **Deceptive** vs **Passphrase**) to inspect live ML predictions.")

# ==================== TAB 2: GENERATOR ====================
with tab_gen:
    st.markdown("### CSPRNG Strong Password & Passphrase Generator")
    st.caption("Generated locally with Python's cryptographically secure `secrets` module (never `random`).")

    gen_mode = st.radio(
        "Generation Mode",
        ["Diceware Passphrase (Recommended & Memorable)", "Random High-Entropy Password"],
        horizontal=True,
    )

    if "generated_pw" not in st.session_state:
        st.session_state["generated_pw"] = generate_passphrase(num_words=5, separator="-", add_number=True)

    g_col1, g_col2 = st.columns([1.15, 1.0], gap="large")
    with g_col1:
        if gen_mode.startswith("Diceware"):
            num_words = st.slider("Number of random words", 4, 7, 5)
            sep = st.selectbox("Word separator", ["-", "_", ".", " "], format_func=lambda s: "(space)" if s == " " else s)
            capitalize = st.checkbox("Capitalize words", value=False)
            add_num = st.checkbox("Append 2-digit random number", value=True)
            if st.button("🎲 Generate Passphrase", type="primary", width="stretch"):
                st.session_state["generated_pw"] = generate_passphrase(num_words, sep, capitalize, add_num)
        else:
            length = st.slider("Password length", 12, 32, 18)
            cc1, cc2 = st.columns(2)
            with cc1:
                use_upper = st.checkbox("Uppercase (A-Z)", value=True)
                use_lower = st.checkbox("Lowercase (a-z)", value=True)
            with cc2:
                use_digits = st.checkbox("Digits (0-9)", value=True)
                use_symbols = st.checkbox("Symbols (!@#$...)", value=True)
            exclude_amb = st.checkbox("Exclude ambiguous chars (O, 0, I, l, 1)", value=False)
            if st.button("🎲 Generate Random Password", type="primary", width="stretch"):
                st.session_state["generated_pw"] = generate_random_password(
                    length, use_upper, use_lower, use_digits, use_symbols, exclude_amb
                )

    with g_col2:
        gen_pw = st.session_state["generated_pw"]
        st.markdown("**Generated Candidate (click copy icon in top-right of box):**")
        st.code(gen_pw, language=None)
        gen_res = analyze_password(gen_pw)
        sc = STRENGTH_COLORS[gen_res.strength_label]
        rc = RISK_COLORS[gen_res.breach_risk_tier]
        m1, m2, m3 = st.columns(3)
        m1.metric("ML Strength", gen_res.strength_label)
        m2.metric("Security Score", f"{gen_res.security_score}/100")
        m3.metric("Breach Risk", f"{gen_res.combined_breach_risk_pct:.1f}%")
        st.markdown(
            f'<div class="privacy-note">Effective entropy: <strong>{gen_res.effective_entropy_bits:.1f} bits</strong> · '
            f'Fast GPU crack estimate: <strong>{html.escape(gen_res.crack_times[-1].human_readable)}</strong> · '
            f'<span style="color:{sc};font-weight:700;">{gen_res.strength_label}</span> / '
            f'<span style="color:{rc};font-weight:700;">{gen_res.breach_risk_tier} Risk</span></div>',
            unsafe_allow_html=True,
        )

# ==================== TAB 3: BATCH AUDIT ====================
with tab_batch:
    st.markdown("### Batch Password Security Audit (In-Memory & Masked)")
    st.caption("Upload a `.csv` (with a `password` column or first column) or `.txt` file, or paste candidates below (up to 500 per run).")

    b_col1, b_col2 = st.columns([1.2, 1.0])
    uploaded = b_col1.file_uploader("Upload CSV or TXT file", type=["csv", "txt"])
    pasted = b_col2.text_area(
        "Or paste one password per line (dummy/test passwords recommended)",
        height=110,
        placeholder="123456\nSunshine2025!\nk9$mP2xQ\ncopper-lantern-river-maple",
    )

    candidates: list[str] = []
    if uploaded is not None:
        raw_bytes = uploaded.getvalue().decode("utf-8", errors="ignore")
        if uploaded.name.lower().endswith(".csv"):
            try:
                tmp_df = pd.read_csv(io.StringIO(raw_bytes), keep_default_na=False)
                col_name = "password" if "password" in tmp_df.columns else tmp_df.columns[0]
                candidates.extend(str(x).strip() for x in tmp_df[col_name].tolist() if str(x).strip())
            except Exception as exc:
                st.error(f"Could not parse CSV: {exc}")
        else:
            candidates.extend(line.strip() for line in raw_bytes.splitlines() if line.strip())
    elif pasted.strip():
        candidates.extend(line.strip() for line in pasted.splitlines() if line.strip())

    if candidates:
        candidates = candidates[:500]
        if st.button("🚀 Run Batch Audit", type="primary"):
            rows = []
            for idx, pw in enumerate(candidates, start=1):
                res = analyze_password(pw)
                rows.append({
                    "#": idx,
                    "Masked Password": mask_password(pw),
                    "Length": res.password_length,
                    "Strength": res.strength_label,
                    "Score (0-100)": res.security_score,
                    "Breach Risk (%)": res.combined_breach_risk_pct,
                    "Risk Tier": res.breach_risk_tier,
                    "Entropy (bits)": res.effective_entropy_bits,
                    "GPU Crack Est.": res.crack_times[-1].human_readable,
                    "Top Patterns": ", ".join(res.patterns_detected[:3]) or "—",
                })
            audit_df = pd.DataFrame(rows)
            st.session_state["batch_audit_df"] = audit_df

        if "batch_audit_df" in st.session_state:
            adf = st.session_state["batch_audit_df"]
            total = len(adf)
            weak_cnt = int((adf["Strength"] == "Weak").sum())
            high_risk_cnt = int(adf["Risk Tier"].isin(["High", "Critical"]).sum())
            avg_score = float(adf["Score (0-100)"].mean())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Audited", total)
            k2.metric("Average Score", f"{avg_score:.1f} / 100")
            k3.metric("Weak Passwords", f"{weak_cnt} ({weak_cnt / total * 100:.0f}%)")
            k4.metric("High/Critical Risk", f"{high_risk_cnt} ({high_risk_cnt / total * 100:.0f}%)")

            ch1, ch2 = st.columns(2)
            with ch1:
                counts = adf["Strength"].value_counts().reindex(["Weak", "Medium", "Strong"], fill_value=0)
                fig_s = go.Figure(
                    go.Bar(
                        x=counts.index.tolist(),
                        y=counts.values.tolist(),
                        marker_color=[STRENGTH_COLORS[k] for k in counts.index],
                        text=counts.values.tolist(),
                        textposition="auto",
                    )
                )
                fig_s.update_layout(title="Strength Distribution", height=260, margin=dict(l=20, r=20, t=42, b=30))
                st.plotly_chart(fig_s, width="stretch")
            with ch2:
                fig_r = go.Figure(go.Histogram(x=adf["Breach Risk (%)"], nbinsx=10, marker_color="#4f46e5"))
                fig_r.update_layout(
                    title="Breach-Risk Score Distribution",
                    xaxis=dict(title="Breach Risk (%)", range=[0, 100]),
                    yaxis=dict(title="Count"),
                    height=260,
                    margin=dict(l=20, r=20, t=42, b=30),
                )
                st.plotly_chart(fig_r, width="stretch")

            st.dataframe(adf, hide_index=True, width="stretch")
            csv_bytes = adf.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Masked Audit Report (CSV)",
                data=csv_bytes,
                file_name="passguard_masked_audit.csv",
                mime="text/csv",
            )
    else:
        st.info("Upload a file or paste test passwords above to run a privacy-preserving masked audit.")

# ==================== TAB 4: MODEL EVALUATION ====================
with tab_eval:
    ds = metrics.get("dataset", {})
    st.markdown("### Trained Model Performance (Group-Aware Anti-Leakage Split)")
    st.caption(
        f"Dataset: **{ds.get('total_samples', 0):,}** passwords split into "
        f"**{ds.get('train_samples', 0):,}** train / **{ds.get('test_samples', 0):,}** held-out test "
        f"across **{ds.get('unique_groups', 0):,}** root-word family groups "
        f"(zero word-family overlap between train and test)."
    )

    dk1, dk2, dk3, dk4 = st.columns(4)
    dk1.metric("Total Samples", f"{ds.get('total_samples', 0):,}")
    dk2.metric("Unseen Test Groups", f"{ds.get('test_groups', 0):,}")
    dk3.metric("Handcrafted Features", ds.get("n_handcrafted_features", 38))
    best_s_metrics = metrics["strength"]["models"][metrics["strength"]["best_model"]]
    dk4.metric("Best Strength Macro F1", f"{best_s_metrics['test_macro_f1']:.4f}")

    st.divider()
    st.markdown("#### 1. Strength Classification (Weak / Medium / Strong)")
    s_models = metrics["strength"]["models"]
    s_rows = []
    for name, m in s_models.items():
        s_rows.append({
            "Model": f"⭐ {name}" if name == metrics["strength"]["best_model"] else name,
            "CV Macro F1 (5-fold)": f"{m['cv_macro_f1_mean']:.4f} ± {m['cv_macro_f1_std']:.4f}",
            "Test Accuracy": m["test_accuracy"],
            "Test Macro F1": m["test_macro_f1"],
            "Test ROC-AUC (OvR)": m["test_roc_auc_ovr"],
            "Test Log Loss": m["test_log_loss"],
        })
    st.dataframe(pd.DataFrame(s_rows), hide_index=True, width="stretch")

    ec1, ec2 = st.columns([1.25, 1.0])
    with ec1:
        names = list(s_models.keys())
        fig_cmp = go.Figure()
        fig_cmp.add_bar(name="5-Fold Group CV F1", x=names, y=[s_models[n]["cv_macro_f1_mean"] for n in names], marker_color="#4f46e5")
        fig_cmp.add_bar(name="Held-Out Test F1", x=names, y=[s_models[n]["test_macro_f1"] for n in names], marker_color="#0ea5e9")
        fig_cmp.update_layout(
            barmode="group",
            title="Strength Classifier Comparison (Macro F1)",
            yaxis=dict(range=[0.7, 1.02], title="Macro F1"),
            height=330,
            margin=dict(l=20, r=20, t=44, b=36),
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig_cmp, width="stretch")
    with ec2:
        chosen_cm_model = st.selectbox("Confusion matrix model", names, index=names.index(metrics["strength"]["best_model"]))
        cm = s_models[chosen_cm_model]["confusion_matrix"]
        labels = metrics["strength"]["labels"]
        fig_cm = go.Figure(
            go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            title=f"Confusion Matrix — {chosen_cm_model}",
            xaxis_title="Predicted",
            yaxis_title="True",
            yaxis=dict(autorange="reversed"),
            height=290,
            margin=dict(l=20, r=20, t=42, b=32),
        )
        st.plotly_chart(fig_cm, width="stretch")

    # Breach risk section
    if metrics.get("breach") is not None:
        st.divider()
        cal_badge = " (Sigmoid Calibrated)" if metrics["breach"].get("calibrated") else " (Raw Probabilities)"
        st.markdown(f"#### 2. Breach-Risk Estimation (Binary Probability){cal_badge}")
        b_models = metrics["breach"]["models"]
        b_rows = []
        for name, m in b_models.items():
            b_rows.append({
                "Model": f"⭐ {name}" if name == metrics["breach"]["best_model"] else name,
                "CV ROC-AUC": f"{m['cv_roc_auc_mean']:.4f} ± {m['cv_roc_auc_std']:.4f}",
                "Test ROC-AUC": m["test_roc_auc"],
                "Test PR-AUC": m["test_pr_auc"],
                "Test F1": m["test_f1"],
                "Test Brier Score": m.get("calibrated_test_brier", m["test_brier"]),
                "Test Log Loss": m.get("calibrated_test_log_loss", m["test_log_loss"]),
            })
        st.dataframe(pd.DataFrame(b_rows), hide_index=True, width="stretch")

        bc1, bc2 = st.columns(2)
        curves = metrics["breach"]["curves"]
        with bc1:
            fig_roc = go.Figure()
            for name, c in curves.items():
                fig_roc.add_scatter(
                    x=c["roc_fpr"],
                    y=c["roc_tpr"],
                    mode="lines",
                    name=f"{name} (AUC={b_models[name]['test_roc_auc']:.3f})",
                )
            fig_roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94a3b8"), name="Random")
            fig_roc.update_layout(
                title="ROC Curves (Unseen Word Families)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=320,
                margin=dict(l=20, r=20, t=44, b=36),
                legend=dict(font=dict(size=10), x=0.35, y=0.05),
            )
            st.plotly_chart(fig_roc, width="stretch")

        with bc2:
            fig_cal = go.Figure()
            for name, c in curves.items():
                fig_cal.add_scatter(x=c["cal_pred"], y=c["cal_true"], mode="lines+markers", name=name)
            fig_cal.add_scatter(
                x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94a3b8"), name="Perfect"
            )
            fig_cal.update_layout(
                title="Probability Calibration (Reliability Curve)",
                xaxis_title="Mean Predicted Breach Probability",
                yaxis_title="Observed Positive Fraction",
                height=320,
                margin=dict(l=20, r=20, t=44, b=36),
                legend=dict(font=dict(size=10), x=0.02, y=0.98),
            )
            st.plotly_chart(fig_cal, width="stretch")

    st.divider()
    st.markdown("#### 3. Global Feature Importances (Permutation Importance on Held-Out Test Set)")
    imp_choice = st.radio(
        "Show feature importances for",
        ["Strength Classification", "Breach-Risk Estimation"] if metrics.get("breach") else ["Strength Classification"],
        horizontal=True,
    )
    imp_list = (
        metrics["strength"]["feature_importances"]
        if imp_choice.startswith("Strength")
        else metrics["breach"]["feature_importances"]
    )[:12][::-1]
    fig_imp = go.Figure(
        go.Bar(
            x=[f["importance"] for f in imp_list],
            y=[f["label"] for f in imp_list],
            orientation="h",
            marker_color="#10b981" if imp_choice.startswith("Strength") else "#ea580c",
        )
    )
    fig_imp.update_layout(
        title=f"Top 12 Features — {imp_choice}",
        xaxis_title="Mean Score Decrease when Permuted",
        height=390,
        margin=dict(l=20, r=20, t=44, b=36),
    )
    st.plotly_chart(fig_imp, width="stretch")

    st.markdown("#### 4. Dataset Breakdown")
    dist_c1, dist_c2 = st.columns(2)
    with dist_c1:
        sdist = ds.get("strength_distribution", {})
        fig_sd = go.Figure(go.Bar(x=list(sdist.keys()), y=list(sdist.values()), marker_color=["#dc2626", "#d97706", "#059669"]))
        fig_sd.update_layout(title="Strength Class Distribution", height=260, margin=dict(l=20, r=20, t=40, b=30))
        st.plotly_chart(fig_sd, width="stretch")
    with dist_c2:
        cdist = ds.get("category_distribution", {})
        sorted_c = sorted(cdist.items(), key=lambda kv: kv[1])
        fig_cd = go.Figure(go.Bar(x=[v for _, v in sorted_c], y=[k for k, _ in sorted_c], orientation="h", marker_color="#6366f1"))
        fig_cd.update_layout(title="Pattern Category Distribution", height=320, margin=dict(l=20, r=20, t=40, b=30))
        st.plotly_chart(fig_cd, width="stretch")

# ==================== TAB 5: METHODOLOGY ====================
with tab_about:
    st.markdown("### Project #74 — Architecture, ML Rigor & Ethics")
    st.markdown(
        """
| Field | Details |
| :--- | :--- |
| **S.No** | 74 |
| **Project Title** | Password Strength Classification and Breach-Risk Estimation Using Machine Learning |
| **Domain** | Cybersecurity / Machine Learning |
| **Core Tech Stack** | `scikit-learn`, `Streamlit`, `pandas`, `NumPy`, `Plotly`, `joblib` |
        """
    )

    m_col1, m_col2 = st.columns(2, gap="large")
    with m_col1:
        st.markdown("#### Dual-Task ML Pipeline")
        st.markdown(
            """
1. **Data Generation & Splitting:** ~18,000 passwords across realistic categories (numeric pins, keyboard walks, repeated chunks, leetspeak, deceptive `Word2025!`, semi-random strings, and NIST-aligned Diceware passphrases). Grouped by root word (`family_group`) using `GroupShuffleSplit` and `StratifiedGroupKFold` so **no word mutation leaks between train and test**.
2. **Feature Engineering (38 features + TF-IDF):**
   - Length, character-class counts/ratios, class balance & transitions
   - Shannon entropy, pool entropy, unique character & bigram ratios
   - Keyboard walks (QWERTY rows/diagonals forward & reverse), sequential runs, repeated chunks
   - Year/date detectors, `Word123!` shape, common suffix, contextual leetspeak count
   - De-leeted dictionary word coverage, word count & separator count (distinguishing passphrases from mutated single words)
   - Character n-grams (`2–4`) via `TfidfVectorizer` for hybrid linear models
3. **Model Selection & Calibration:** Compares `LogisticRegression (Hybrid)`, `RandomForest`, `HistGradientBoosting`, and `MLPClassifier`. Selects winners on 5-fold group CV and checks sigmoid probability calibration on the breach-risk estimator via Brier score.
4. **Deterministic Guardrails (Transparently Separated):** Exact/normalized offline breach list matching and optional live **HIBP k-anonymity** lookup augment (never silently falsify) raw ML probabilities.
            """
        )
    with m_col2:
        st.markdown("#### Why Dual-Task Modeling Matters")
        st.markdown(
            """
- A traditional regex checker marks **`Sunshine2025!`** as *"Strong"* because it satisfies upper + lower + digit + symbol rules — yet rule-based GPU cracking attacks crack it rapidly.
- Our dual-task model distinguishes **Strength** (`Medium`, not Strong) from **Breach Risk** (**High**), while correctly rewarding **`copper-lantern-river-maple`** (long lowercase Diceware passphrase, aligned with **NIST SP 800-63B**).
- Conversely, a short random string like **`k9$mP2xQ`** is **Medium** strength (too short against brute force) yet **Low** human-pattern breach risk.
            """
        )
        st.markdown("#### Privacy & Ethical Safeguards")
        st.markdown(
            """
- **Zero persistence:** Submitted passwords live solely in Python memory during inference.
- **k-Anonymity HIBP:** Disabled by default. When enabled, computes SHA-1 locally and transmits only the first 5 hex characters (`https://api.pwnedpasswords.com/range/{prefix}`).
- **CSPRNG Generator:** Uses Python `secrets` (OS cryptographic randomness).
- **Masked Batch Reports:** Downloaded CSV reports never include plaintext passwords.
            """
        )

    st.markdown("#### Retraining on External Public Datasets (Kaggle / RockYou)")
    st.code(
        "# Train on an external CSV containing columns: password,strength (0=Weak, 1=Medium, 2=Strong)\n"
        ".venv/bin/python -m src.train --input-csv path/to/kaggle_passwords.csv",
        language="bash",
    )
    st.caption(
        "Limitations: Default bundled dataset is synthetically generated from public password-security patterns "
        "and ordinary English words — no private leaked credentials are included. Real-world deployment should "
        "pair ML risk scoring with Argon2id hashing, MFA/passkeys, rate limiting, and a full HIBP/breach bloom filter."
    )
