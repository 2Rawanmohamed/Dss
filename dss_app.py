"""
Supplier Selection Decision Support System (DSS)
Techniques: AHP (Analytical Hierarchy Process) + TOPSIS
Run:  streamlit run dss_app.py
All algorithms are implemented from scratch with NumPy/Pandas so the team can explain every step.
"""
import html
import pathlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Supplier Selection DSS", page_icon="🧭", layout="wide")

# Force the light theme (the colours of this app are designed for it). Streamlit reads this file at start-up,
# so if it did not exist before, stop the app (Ctrl+C) and run it once more.
_cfg = pathlib.Path(__file__).resolve().parent / ".streamlit" / "config.toml"
if not _cfg.exists():
    try:
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text(
            '[theme]\nbase = "light"\nprimaryColor = "#0F5C5A"\nbackgroundColor = "#EEF2EE"\n'
            'secondaryBackgroundColor = "#FFFFFF"\ntextColor = "#1B2A2F"\n', encoding="utf-8")
    except OSError:
        pass

# ----------------------------------------------------------------------------------
# Look & feel
# ----------------------------------------------------------------------------------
INK, TEAL, AMBER, SAGE, MUTED, RED = "#1B2A2F", "#0F5C5A", "#E09F3E", "#EEF2EE", "#667579", "#B5483A"
PALETTE = [TEAL, AMBER, "#5B8E7D", "#A3B18A", "#8C5E58", "#3D5A80", "#98C1D9", "#EE6C4D"]

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=Manrope:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput, .stSelectbox {{ font-family: 'Manrope', system-ui, sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Bricolage Grotesque', 'Manrope', sans-serif !important; color: {INK}; letter-spacing: -0.01em; }}
.stApp {{ background: {SAGE}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
.hero {{ background: {INK}; color: #fff; border-radius: 18px; padding: 28px 34px; margin-bottom: 18px;
        border-left: 8px solid {AMBER}; display:flex; justify-content:space-between; align-items:center; gap:24px; flex-wrap:wrap; }}
.hero h1 {{ color:#fff !important; margin:0; font-size: 2.1rem; }}
.hero p {{ color:#C9D6D3; margin:6px 0 0 0; max-width: 640px; }}
.pill {{ display:inline-block; padding:6px 14px; border-radius:999px; font-weight:600; font-size:.85rem; margin-left:8px; }}
.pill.a {{ background:{TEAL}; color:#fff; }} .pill.b {{ background:{AMBER}; color:{INK}; }}
.chip {{ display:inline-block; background:#fff; border:1px solid #D5DDD8; border-radius:10px; padding:6px 12px; margin:4px 6px 4px 0; font-size:.9rem; }}
.chip.cost {{ border-left:4px solid {RED}; }} .chip.benefit {{ border-left:4px solid {TEAL}; }}
.card {{ background:#fff; border-radius:14px; padding:18px 22px; border:1px solid #DCE4DF; }}
.winner {{ background:{TEAL}; color:#fff; border-radius:16px; padding:22px 28px; }}
.winner h2 {{ color:#fff !important; margin:0; }} .winner p {{ color:#D5ECE9; margin:4px 0 0 0; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background:#fff; border-radius:10px 10px 0 0; padding: 10px 18px; font-weight:600; }}
.stTabs [aria-selected="true"] {{ background:{TEAL} !important; color:#fff !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{AMBER}; }}
div[data-testid="stMetric"] {{ background:#fff; border:1px solid #DCE4DF; border-radius:14px; padding:14px 18px; }}
.stButton>button, .stDownloadButton>button {{ border-radius:10px; font-weight:600; }}

/* ---- readable in both light and dark mode: force dark text on the light page ---- */
:root {{ color-scheme: light; }}
[data-testid="stHeader"] {{ background: {SAGE} !important; }}
[data-testid="stSidebar"] {{ background: #FFFFFF !important; }}
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] h4,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: {INK} !important; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong, [data-testid="stMarkdownContainer"] em,
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label, [data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"], [data-testid="stRadio"] label p, [data-testid="stTable"] td, [data-testid="stTable"] th {{ color: {INK} !important; }}
[data-testid="stTable"] table {{ background: #FFFFFF !important; }}
[data-testid="stMetric"] * {{ color: {INK} !important; }}
.stTabs [data-baseweb="tab"] p {{ color: {INK} !important; }}
.stTabs [aria-selected="true"] p {{ color: #FFFFFF !important; }}
.chip {{ color: {INK} !important; }}
[data-baseweb="input"] > div, [data-baseweb="textarea"], [data-baseweb="select"] > div {{ background: #FFFFFF !important; }}
input, textarea {{ color: {INK} !important; -webkit-text-fill-color: {INK} !important; background: #FFFFFF !important; }}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button {{ background: #FFFFFF !important; color: {INK} !important; border: 1px solid #C9D3CE !important; }}
[data-testid="stButton"] button[kind="primary"], [data-testid="stButton"] [data-testid="stBaseButton-primary"] {{ background: {TEAL} !important; border: 1px solid {TEAL} !important; }}
[data-testid="stButton"] [data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p, [data-testid="stButton"] button[kind="primary"] p {{ color: #FFFFFF !important; }}
/* dark cards keep their light text (must come last, with higher specificity) */
[data-testid="stMarkdownContainer"] .hero h1 {{ color: #FFFFFF !important; }}
[data-testid="stMarkdownContainer"] .hero p {{ color: #C9D6D3 !important; }}
[data-testid="stMarkdownContainer"] .hero p b {{ color: #FFFFFF !important; }}
[data-testid="stMarkdownContainer"] .winner h2 {{ color: #FFFFFF !important; }}
[data-testid="stMarkdownContainer"] .winner p {{ color: #D5ECE9 !important; }}
[data-testid="stMarkdownContainer"] .pill.a {{ color: #FFFFFF !important; }}
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------------
# Sample data (a realistic default scenario the team can edit)
# ----------------------------------------------------------------------------------
SAMPLE_CRITERIA = pd.DataFrame(
    {
        "Criterion": ["Cost", "Quality", "Delivery time"],
        "Direction": ["Cost", "Benefit", "Cost"],
        "Unit": ["EGP k / ton", "score 1-10", "days"],
    }
)
SAMPLE_MATRIX = pd.DataFrame(
    {
        "Alternative": ["Nile Paper Mills", "EuroKraft (imported)", "Delta Cellulose"],
        "Cost": [24, 31, 26],
        "Quality": [7, 9, 8],
        "Delivery time": [5, 20, 8],
    }
)
SAMPLE_PAIRS = {  # row criterion vs column criterion (Saaty scale; <1 means the column criterion is more important)
    ("Cost", "Quality"): 2.0, ("Cost", "Delivery time"): 3.0, ("Quality", "Delivery time"): 2.0,
}
DEFAULT_ALTS = list(SAMPLE_MATRIX["Alternative"])
SAATY = [1 / k for k in range(9, 1, -1)] + [float(k) for k in range(1, 10)]
RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


# ----------------------------------------------------------------------------------
# Algorithms (from scratch)
# ----------------------------------------------------------------------------------
def ahp_priorities(A):
    """AHP as taught in the lecture: divide every cell by its column sum, the row average is the weight.
    lambda_max = mean((A w) / w); CI = (lambda_max - n) / (n - 1); CR = CI / RI."""
    n = len(A)
    norm = A / A.sum(axis=0)
    w = norm.mean(axis=1)
    lam = float(np.mean((A @ w) / w))
    ci = (lam - n) / (n - 1) if n > 1 else 0.0
    cr = ci / RI[n] if RI.get(n, 0) > 0 else 0.0
    return w, lam, ci, cr, norm


def ahp_eigen(A):
    """Exact principal eigenvector (used only to cross-check the lecture method)."""
    vals, vecs = np.linalg.eig(A)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    return w / w.sum()


def ahp_local_priorities(X, is_cost):
    """Alternatives vs each criterion: ratio-scale pairwise matrix a_ab = v_a/v_b (benefit) or v_b/v_a (cost).
    Such a matrix is perfectly consistent, so every AHP method gives the same normalised values."""
    V = np.where(is_cost[None, :], 1.0 / X, X)
    return V / V.sum(axis=0)


def topsis(X, w, is_cost):
    R = X / np.sqrt((X ** 2).sum(axis=0))
    V = R * w
    best = np.where(is_cost, V.min(axis=0), V.max(axis=0))
    worst = np.where(is_cost, V.max(axis=0), V.min(axis=0))
    dp = np.sqrt(((V - best) ** 2).sum(axis=1))
    dm = np.sqrt(((V - worst) ** 2).sum(axis=1))
    c = dm / (dp + dm)
    return R, V, best, worst, dp, dm, c


def rank_of(scores):
    return pd.Series(scores).rank(ascending=False, method="min").astype(int).to_numpy()


def reweight(w, j, t):
    out = w.copy()
    mask = np.arange(len(w)) != j
    out[mask] = w[mask] / w[mask].sum() * (1 - t)
    out[j] = t
    return out


def hand_ahp(A, L, dec=3):
    """AHP the way it is done on paper: normalise columns, average rows, round every step."""
    N = np.round(A / A.sum(axis=0), dec)
    w = np.round(N.mean(axis=1), dec)
    return w, np.round(np.round(L, dec) @ w, dec)


def hand_topsis(X, w, is_cost, dec=4):
    """TOPSIS the way it is done on paper: every intermediate table rounded."""
    R = np.round(X / np.sqrt((X ** 2).sum(axis=0)), dec)
    V = np.round(R * w, dec)
    best = np.where(is_cost, V.min(axis=0), V.max(axis=0))
    worst = np.where(is_cost, V.max(axis=0), V.min(axis=0))
    dp = np.round(np.sqrt(((V - best) ** 2).sum(axis=1)), dec)
    dm = np.round(np.sqrt(((V - worst) ** 2).sum(axis=1)), dec)
    return np.round(dm / (dp + dm), dec)


def build_base(old, alt_names, crit_names):
    """Decision matrix for the current alternatives/criteria, keeping old values by position."""
    base = pd.DataFrame({"Alternative": alt_names})
    for c in crit_names:
        s_old = pd.to_numeric(old[c], errors="coerce") if c in old.columns else pd.Series(dtype=float)
        fill = float(s_old.median()) if s_old.notna().any() else 1.0
        base[c] = [float(s_old.iloc[i]) if i < len(s_old) and pd.notna(s_old.iloc[i]) else fill for i in range(len(alt_names))]
    return base


def style_fig(fig, h=360):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff",
        font=dict(family="Manrope, sans-serif", color=INK), legend=dict(orientation="h", y=-0.2),
    )
    return fig


def show(df, fmt="{:.4f}"):
    st.dataframe(df.style.format(fmt), width="stretch")


# ----------------------------------------------------------------------------------
# Header + sidebar
# ----------------------------------------------------------------------------------
company = st.session_state.get("company", "DeltaPack Egypt")
st.markdown(
    f"""<div class="hero"><div><h1>Supplier Selection DSS</h1>
    <p>A decision support system for <b>{html.escape(company)}</b>: compare suppliers with two multi-criteria techniques and get a justified recommendation.</p></div>
    <div><span class="pill a">AHP</span><span class="pill b">TOPSIS</span></div></div>""",
    unsafe_allow_html=True,
)

_b1, _b2 = st.columns([1, 4])
calc_clicked = _b1.button("Calculate", type="primary", width="stretch")
_b2.caption("Results also update automatically when you change any input. Press Calculate to recompute and confirm the recommendation.")

with st.sidebar:
    st.header("How to use")
    st.markdown(
        "1. **A** – describe the problem and name the alternatives\n2. **B** – enter criteria, values and judgments\n"
        "3. **C** – review every calculation step\n4. **D** – read the results and recommendation\n5. **E** – see how the algorithms work"
    )
    st.caption("Change any input and every result updates automatically.")
    if st.button("Reset to sample data", width="stretch"):
        st.session_state.clear()
        st.rerun()

tabA, tabB, tabC, tabD, tabE = st.tabs(
    ["A  Problem definition", "B  Data input", "C  Apply techniques", "D  Results & recommendation", "E  How it works"]
)

# ----------------------------------------------------------------------------------
# A. Problem definition
# ----------------------------------------------------------------------------------
with tabA:
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Company and problem")
        st.text_input("Company name", "DeltaPack Egypt", key="company")
        st.text_input("Industry", "Corrugated packaging manufacturing, Alexandria", key="industry")
        st.text_area(
            "Business problem",
            "Our current kraft-paper supplier raised prices twice this year and delivery has become unreliable. "
            "Management must choose one main supplier for the next two years.",
            key="problem", height=130,
        )
        st.text_input("Decision goal", "Select the supplier that gives the best balance of cost, quality and delivery time.", key="goal")
        st.subheader("Alternatives")
        n_alts = int(st.number_input("Number of alternatives", min_value=2, max_value=8, value=3, step=1, key="n_alts"))
        alt_names = []
        _ac = st.columns(2)
        for _i in range(n_alts):
            _d = DEFAULT_ALTS[_i] if _i < len(DEFAULT_ALTS) else f"Alternative {_i + 1}"
            alt_names.append(_ac[_i % 2].text_input(f"Alternative {_i + 1}", _d, key=f"alt_name_{_i}").strip())
    with c2:
        st.subheader("Decision criteria")
        alt_box = st.container()
        st.markdown(
            "**Why these two techniques?**  \n"
            "*AHP* captures management's judgment about how important each criterion is (pairwise comparison, with a consistency check). "
            "*TOPSIS* ranks alternatives by their geometric distance to the ideal and worst solutions. "
            "Comparing both shows whether the decision is robust."
        )

# ----------------------------------------------------------------------------------
# B. Data input
# ----------------------------------------------------------------------------------
ok = True
with tabB:
    st.subheader("1 · Criteria")
    st.caption("Add or remove rows. Direction tells the algorithms whether higher is better (Benefit) or lower is better (Cost).")
    crit_in = st.data_editor(
        SAMPLE_CRITERIA, num_rows="dynamic", width="stretch", key="crit_editor",
        column_config={"Direction": st.column_config.SelectboxColumn("Direction", options=["Benefit", "Cost"], required=True)},
    )
    crit_df = crit_in.dropna(subset=["Criterion"]).copy()
    crit_df["Criterion"] = crit_df["Criterion"].astype(str).str.strip()
    crit_df = crit_df[crit_df["Criterion"] != ""]
    crit_df["Direction"] = crit_df["Direction"].fillna("Benefit")
    names = list(crit_df["Criterion"])
    is_cost = (crit_df["Direction"] == "Cost").to_numpy()

    if len(names) < 2 or len(names) > 10 or len(set(names)) != len(names):
        st.error("Enter between 2 and 10 criteria with unique names.")
        ok = False

    if not (len(alt_names) >= 2 and all(alt_names) and len(set(alt_names)) == len(alt_names)):
        st.error("Go to tab A: every alternative needs a unique, non-empty name.")
        ok = False

    if ok:
        sig = (tuple(names), tuple(alt_names))
        if "mx_current" not in st.session_state:
            st.session_state.mx_current = SAMPLE_MATRIX.copy()
        if st.session_state.get("mx_sig") != sig:
            st.session_state.mx_base = build_base(st.session_state.mx_current, alt_names, names)
            st.session_state.mx_sig = sig

        st.subheader("2 · Decision matrix (performance of each alternative)")
        st.caption("The alternatives and their names come from tab A. Enter one value per criterion (↓ lower is better, ↑ higher is better).")
        units = dict(zip(crit_df["Criterion"], crit_df["Unit"].fillna("")))
        cfg = {n: st.column_config.NumberColumn(f"{n} ({'↓' if c else '↑'} {units.get(n, '')})".strip(), min_value=0.0001, format="%g")
               for n, c in zip(names, is_cost)}
        mx_in = st.data_editor(
            st.session_state.mx_base, num_rows="fixed", width="stretch", disabled=["Alternative"],
            key=f"mx_editor_{abs(hash(sig))}", column_config=cfg,
        )
        st.session_state.mx_current = mx_in
        mx = mx_in.copy()
        if mx[names].isna().any().any() or (mx[names].apply(pd.to_numeric, errors="coerce") <= 0).any().any():
            st.error("Every alternative needs a positive number for every criterion.")
            ok = False

    if ok:
        alts = list(mx["Alternative"].astype(str))
        X = mx[names].astype(float).to_numpy()
        n, m = X.shape

        st.subheader("3 · Criteria importance (pairwise comparison, Saaty 1-9 scale)")
        st.caption("For each pair, choose which criterion matters more to management and by how much.")
        A = np.ones((m, m))
        cols = st.columns(2)
        k = 0
        for i in range(m):
            for j in range(i + 1, m):
                a, b = names[i], names[j]

                def fmt(x, a=a, b=b):
                    if x == 1:
                        return "Equal importance"
                    return f"{a} is {round(x)}× more important" if x > 1 else f"{b} is {round(1 / x)}× more important"

                v = cols[k % 2].select_slider(
                    f"{a}  vs  {b}", options=SAATY, value=SAMPLE_PAIRS.get((a, b), 1.0), format_func=fmt, key=f"pw::{a}::{b}"
                )
                A[i, j], A[j, i] = v, 1 / v
                k += 1

# Fill the live summary on tab A
with alt_box:
    if ok:
        st.markdown("Criteria (red = lower is better, teal = higher is better)")
        st.markdown(
            "".join(f'<span class="chip {"cost" if c else "benefit"}">{html.escape(nm)}</span>' for nm, c in zip(names, is_cost)),
            unsafe_allow_html=True,
        )
        st.caption("Criteria and the values of each alternative are entered in tab B.")
    else:
        st.info("Complete the inputs in tabs A and B to see the criteria here.")

# ----------------------------------------------------------------------------------
# Computations
# ----------------------------------------------------------------------------------
if ok:
    w_ahp, lam, ci, cr, A_norm = ahp_priorities(A)
    L = ahp_local_priorities(X, is_cost)
    ahp_score = L @ w_ahp
    ahp_rank = rank_of(ahp_score)

# ----------------------------------------------------------------------------------
# C. Apply techniques
# ----------------------------------------------------------------------------------
with tabC:
    if not ok:
        st.info("Fix the inputs in tab B first.")
    else:
        tA, tT = st.tabs(["Technique 1 · AHP", "Technique 2 · TOPSIS"])

        with tA:
            st.markdown("**Step 1 – Pairwise comparison matrix of the criteria**")
            show(pd.DataFrame(A, index=names, columns=names), "{:.3f}")
            st.markdown("**Step 2 – Normalise each column, then average each row → criteria weights**")
            show(pd.DataFrame(A_norm, index=names, columns=names), "{:.3f}")
            g1, g2 = st.columns([3, 2])
            with g1:
                fig = px.bar(x=w_ahp * 100, y=names, orientation="h", color_discrete_sequence=[TEAL], labels={"x": "Weight (%)", "y": ""})
                fig.update_layout(title="Criteria weights (AHP)", yaxis=dict(autorange="reversed"))
                st.plotly_chart(style_fig(fig, 300), width="stretch")
            with g2:
                st.metric("Largest eigenvalue λmax", f"{lam:.3f}")
                st.metric("Consistency index (CI)", f"{ci:.4f}")
                st.metric("Consistency ratio (CR)", f"{cr:.3f}")
                if cr < 0.10:
                    st.success("CR < 0.10: the judgments are consistent.")
                else:
                    st.warning("CR ≥ 0.10: judgments are inconsistent. Revisit the pairwise comparisons in tab B.")
            st.markdown("**Step 3 – Local priorities of the alternatives under each criterion**")
            show(pd.DataFrame(L, index=alts, columns=names))
            st.markdown("**Step 4 – Global score = Σ (criterion weight × local priority)**")
            res = pd.DataFrame({"AHP score": ahp_score, "Rank": ahp_rank}, index=alts).sort_values("Rank")
            st.dataframe(res.style.format({"AHP score": "{:.4f}"}), width="stretch")

        with tT:
            src = st.radio("Criteria weights for TOPSIS", ["Use AHP weights", "Enter weights manually"], horizontal=True)
            if src == "Use AHP weights":
                w_top = w_ahp.copy()
            else:
                st.caption("Set relative importance (0-100); weights are normalised automatically.")
                raw = np.array([st.slider(nm, 0, 100, int(round(100 / m)), key=f"mw::{nm}") for nm in names], dtype=float)
                w_top = raw / raw.sum() if raw.sum() > 0 else np.ones(m) / m
            R, V, best, worst, dp, dm, closeness = topsis(X, w_top, is_cost)
            top_rank = rank_of(closeness)
            st.markdown("**Step 1 – Normalised matrix:** r = x / √Σx²")
            show(pd.DataFrame(R, index=alts, columns=names))
            st.markdown("**Step 2 – Weighted normalised matrix:** v = w × r")
            show(pd.DataFrame(V, index=alts, columns=names))
            st.markdown("**Step 3 – Ideal best (A⁺) and ideal worst (A⁻)**")
            show(pd.DataFrame([best, worst], index=["A⁺ (best)", "A⁻ (worst)"], columns=names))
            st.markdown("**Step 4 – Distances and closeness coefficient:** C = D⁻ / (D⁺ + D⁻)")
            res_t = pd.DataFrame({"D⁺": dp, "D⁻": dm, "Closeness C": closeness, "Rank": top_rank}, index=alts).sort_values("Rank")
            st.dataframe(res_t.style.format({"D⁺": "{:.4f}", "D⁻": "{:.4f}", "Closeness C": "{:.4f}"}), width="stretch")

# ----------------------------------------------------------------------------------
# D. Results & recommendation
# ----------------------------------------------------------------------------------
with tabD:
    if not ok:
        st.info("Fix the inputs in tab B first.")
    else:
        shr_a, shr_t = ahp_score / ahp_score.sum(), closeness / closeness.sum()
        consensus = (shr_a + shr_t) / 2
        avg_rank = (ahp_rank + top_rank) / 2
        order = np.lexsort((-consensus, avg_rank))
        win = int(order[0])
        same = int(np.argmax(ahp_score)) == int(np.argmax(closeness))
        rho = np.corrcoef(ahp_rank, top_rank)[0, 1] if n >= 3 and ahp_rank.std() > 0 and top_rank.std() > 0 else np.nan

        # drivers of the winner (AHP view: weighted advantage over the average alternative)
        adv = (L[win] - L.mean(axis=0)) * w_ahp
        strong = [names[i] for i in np.argsort(-adv)[:2] if adv[i] > 0]
        weak = [names[i] for i in np.argsort(adv)[:1] if adv[i] < 0]

        verdict = (
            "Both techniques rank it first, so the recommendation is robust."
            if same else
            "The techniques disagree on first place; it is chosen for the best average rank across both."
        )
        st.markdown(
            f"""<div class="winner"><p>Recommended decision</p><h2>{html.escape(alts[win])}</h2><p>{verdict}</p></div>""",
            unsafe_allow_html=True,
        )
        st.write("")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("AHP score", f"{ahp_score[win]:.3f}", f"rank {ahp_rank[win]}", delta_color="off")
        k2.metric("TOPSIS closeness", f"{closeness[win]:.3f}", f"rank {top_rank[win]}", delta_color="off")
        k3.metric("Same winner?", "Yes" if same else "No")
        k4.metric("Rank correlation", "n/a" if np.isnan(rho) else f"{rho:.2f}")

        expl = f"**Why {alts[win]}?** "
        if strong:
            expl += "It stands out on " + " and ".join(f"**{s}**" for s in strong) + ", which carry large weights in management's judgments. "
        if weak:
            expl += f"Its weakest relative area is **{weak[0]}**. "
        runner = int(order[1])
        expl += f"The runner-up is **{alts[runner]}**."
        if cr >= 0.10:
            expl += "  \n⚠️ The AHP judgments are not fully consistent (CR ≥ 0.10), so treat the ranking with caution."
        st.markdown(expl)

        st.subheader("Ranking of alternatives")
        table = pd.DataFrame(
            {"AHP score": ahp_score, "AHP rank": ahp_rank, "TOPSIS closeness": closeness, "TOPSIS rank": top_rank,
             "Average rank": avg_rank}, index=alts,
        ).loc[[alts[i] for i in order]]
        st.dataframe(
            table.style.format({"AHP score": "{:.4f}", "TOPSIS closeness": "{:.4f}", "Average rank": "{:.1f}"}),
            width="stretch",
        )
        st.download_button("Download results (CSV)", table.to_csv().encode("utf-8"), "dss_results.csv", "text/csv")

        st.subheader("Charts")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_bar(name="AHP", x=alts, y=ahp_score / ahp_score.max(), marker_color=TEAL)
            fig.add_bar(name="TOPSIS", x=alts, y=closeness / closeness.max(), marker_color=AMBER)
            fig.update_layout(barmode="group", title="Scores relative to the best alternative (1 = best)")
            st.plotly_chart(style_fig(fig), width="stretch")
        with c2:
            contrib = pd.DataFrame(L * w_ahp, index=alts, columns=names).reset_index(names="Alternative").melt("Alternative", var_name="Criterion", value_name="Contribution")
            fig = px.bar(contrib, x="Alternative", y="Contribution", color="Criterion", color_discrete_sequence=PALETTE)
            fig.update_layout(title="What drives each AHP score", barmode="stack")
            st.plotly_chart(style_fig(fig), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            rng = X.max(axis=0) - X.min(axis=0)
            rng[rng == 0] = 1
            good = np.where(is_cost, (X.max(axis=0) - X) / rng, (X - X.min(axis=0)) / rng)
            fig = go.Figure()
            for i in order[:3]:
                fig.add_trace(go.Scatterpolar(r=list(good[i]) + [good[i][0]], theta=names + [names[0]], name=alts[i], fill="toself", opacity=0.55,
                                              line_color=PALETTE[len(fig.data) % len(PALETTE)]))
            fig.update_layout(title="Top 3 alternatives: performance profile (outer = better)", polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)))
            st.plotly_chart(style_fig(fig), width="stretch")
        with c4:
            fig = go.Figure()
            fig.add_scatter(x=dp, y=dm, mode="markers+text", text=alts, textposition="top center",
                            marker=dict(size=14, color=AMBER, line=dict(width=1, color=INK)))
            fig.update_layout(title="TOPSIS: distance to ideal (D⁺) vs to worst (D⁻)", xaxis_title="D⁺ (smaller is better)", yaxis_title="D⁻ (larger is better)")
            st.plotly_chart(style_fig(fig), width="stretch")

        st.subheader("Sensitivity analysis")
        s1, s2 = st.columns([1, 3])
        with s1:
            crit_s = st.selectbox("Criterion to vary", names)
            meth_s = st.radio("Technique", ["AHP", "TOPSIS"], horizontal=True)
        j = names.index(crit_s)
        grid = np.linspace(0.02, 0.9, 23)
        base = w_ahp if meth_s == "AHP" else w_top
        scores = np.array([(L @ reweight(base, j, t)) if meth_s == "AHP" else topsis(X, reweight(base, j, t), is_cost)[6] for t in grid])
        with s2:
            fig = go.Figure()
            for i, a in enumerate(alts):
                fig.add_scatter(x=grid * 100, y=scores[:, i], name=a, mode="lines", line=dict(color=PALETTE[i % len(PALETTE)], width=3))
            fig.add_vline(x=base[j] * 100, line_dash="dot", line_color=MUTED, annotation_text="current weight")
            fig.update_layout(title=f"{meth_s} score as the weight of '{crit_s}' changes", xaxis_title=f"Weight of {crit_s} (%)", yaxis_title="Score")
            st.plotly_chart(style_fig(fig), width="stretch")
        winners = {alts[int(np.argmax(r))] for r in scores}
        if len(winners) == 1:
            st.success(f"The winner stays **{next(iter(winners))}** for any weight of {crit_s} between 2% and 90%.")
        else:
            st.warning(f"The winner changes when the weight of {crit_s} moves: {', '.join(sorted(winners))}.")

        st.subheader("Comparison between the two techniques")
        st.table(pd.DataFrame(
            {
                "AHP": ["Pairwise judgments (Saaty 1-9)", "Ratio of values within each criterion", "Weighted sum (full trade-offs)", "Yes (consistency ratio)", "Captures expert judgment, transparent", "Many comparisons if criteria are many"],
                "TOPSIS": ["Weights + decision matrix", "Vector normalisation", "Distance to ideal and worst points", "No built-in check", "Fast, handles many alternatives", "Depends on the chosen weights"],
            },
            index=["Input needed", "Normalisation", "Logic", "Judgment check", "Strength", "Limitation"],
        ))

# ----------------------------------------------------------------------------------
# Verification: manual calculation vs program
# ----------------------------------------------------------------------------------
with tabD:
    if ok:
        st.subheader("Verification: manual calculation vs program")
        st.caption("Manual = the calculation done on paper (every table rounded: AHP to 3 decimals, TOPSIS to 4). Program = full precision.")
        w_hand, S_hand = hand_ahp(A, L)
        C_hand = hand_topsis(X, np.round(w_top, 3), is_cost)
        w_eig = ahp_eigen(A)
        v1, v2 = st.columns(2)
        with v1:
            wt = pd.DataFrame({"Manual": w_hand, "Program": w_ahp, "Exact eigenvector": w_eig}, index=names)
            wt["Manual - Program"] = wt["Manual"] - wt["Program"]
            st.markdown("**AHP criteria weights**")
            st.dataframe(wt.style.format("{:.4f}"), width="stretch")
        with v2:
            sc = pd.DataFrame(
                {"AHP manual": S_hand, "AHP program": ahp_score, "TOPSIS manual": C_hand, "TOPSIS program": closeness}, index=alts)
            st.markdown("**Scores**")
            st.dataframe(sc.style.format("{:.4f}"), width="stretch")

        # independent checks
        Lc = np.zeros_like(L)
        for jj in range(m):
            vv = np.where(is_cost[jj], 1.0 / X[:, jj], X[:, jj])
            Lc[:, jj] = ahp_eigen(vv[:, None] / vv[None, :])
        checks = [("AHP scores: explicit pairwise matrices + exact eigenvector vs our formula", float(np.abs(Lc @ w_ahp - ahp_score).max()), 1e-6)]
        try:
            from pymcdm.methods import TOPSIS as PyTOPSIS
            from pymcdm.normalizations import vector_normalization
            ref = np.asarray(PyTOPSIS(normalization_function=vector_normalization)(X, w_top, np.where(is_cost, -1, 1)), dtype=float)
            checks.append(("TOPSIS: PyMCDM library vs our code", float(np.abs(ref - closeness).max()), 1e-6))
        except ImportError:
            st.info("Install PyMCDM (pip install pymcdm) to also verify TOPSIS against the library.")
        checks.append(("AHP weights: exact eigenvector vs row-average method (approximation)", float(np.abs(w_eig - w_ahp).max()), 0.01))
        chk = pd.DataFrame(
            {"Max difference": [c[1] for c in checks], "Result": ["Match" if c[1] < c[2] else "Check" for c in checks]},
            index=[c[0] for c in checks])
        st.markdown("**Independent checks (full precision)**")
        st.dataframe(chk.style.format({"Max difference": "{:.2e}"}), width="stretch")

        same_rank = bool((rank_of(S_hand) == ahp_rank).all() and (rank_of(C_hand) == top_rank).all())
        if all(c[1] < c[2] for c in checks):
            st.success("All checks pass. " + ("The manual calculation gives the same ranking as the program." if same_rank else "The manual rounding changes the ranking, so keep more decimals."))
        else:
            st.error("A check failed. Review the inputs.")
        st.markdown(
            "**Why do manual and program values differ slightly?** On paper every table is rounded to 3 or 4 decimals. "
            "The program keeps full precision. The row-average method used in the lecture is also an approximation of the exact "
            "eigenvector; when the judgments are consistent (CR < 0.10) the two are almost identical and the ranking is the same."
        )

# ----------------------------------------------------------------------------------
# E. How it works
# ----------------------------------------------------------------------------------
with tabE:
    e1, e2 = st.columns(2)
    with e1:
        st.subheader("AHP")
        st.markdown("1. Build the reciprocal matrix **A** where a_ij is how much more important criterion *i* is than *j* (a_ji = 1 / a_ij).")
        st.markdown("2. Divide every cell by its column sum, then average each row. The row average is the criterion weight **w**:")
        st.latex(r"\bar a_{ij}=\frac{a_{ij}}{\sum_i a_{ij}}, \qquad w_i=\frac{1}{n}\sum_j \bar a_{ij}")
        st.markdown("3. Check consistency:")
        st.latex(r"\lambda_{max}=\frac{1}{n}\sum_i \frac{(Aw)_i}{w_i}, \quad CI=\frac{\lambda_{max}-n}{n-1}, \quad CR=\frac{CI}{RI}<0.10")
        st.markdown("4. For every criterion, compare the alternatives by the ratio of their values (inverted for cost criteria) and normalise to get local priorities **L**.")
        st.markdown("5. Global score:")
        st.latex(r"S_a = \sum_{j} w_j \, L_{a j}")
    with e2:
        st.subheader("TOPSIS")
        st.markdown("1. Normalise the decision matrix:")
        st.latex(r"r_{ij} = \frac{x_{ij}}{\sqrt{\sum_i x_{ij}^2}}")
        st.markdown("2. Apply the weights: v_ij = w_j · r_ij.\n3. Find the ideal best A⁺ (max for benefit, min for cost) and ideal worst A⁻.\n4. Measure the distance of each alternative to both:")
        st.latex(r"D_i^{+}=\sqrt{\sum_j (v_{ij}-A_j^{+})^2}, \qquad D_i^{-}=\sqrt{\sum_j (v_{ij}-A_j^{-})^2}")
        st.markdown("5. Closeness coefficient (higher is better):")
        st.latex(r"C_i = \frac{D_i^{-}}{D_i^{+}+D_i^{-}}")
    st.info("Both algorithms are implemented from scratch with NumPy in `dss_app.py` (functions `ahp_priorities`, `ahp_local_priorities`, `topsis`).")

if calc_clicked:
    if ok:
        st.toast(f"Calculated. Recommended: {alts[win]} (AHP {ahp_score[win]:.3f}, TOPSIS {closeness[win]:.3f})", icon="✅")
    else:
        st.toast("Fix the inputs in tabs A and B first.", icon="⚠️")

