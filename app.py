import html
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from reviews import classify
except Exception:  # keeps the dashboard running if the model file is missing
    classify = None

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ServeInsight | Customer feedback analytics",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path("data/reviews.csv")
MAX_AUTO_CLASSIFY = 3000  # rows classified automatically when labels are missing
MAX_BATCH = 2000          # rows allowed in a batch upload

PAGES = ["Overview", "Analyze review", "Complaint analytics", "About the model"]

THEMES = [
    "Late Delivery", "Cold Food", "Wrong Item", "Rude Staff",
    "Price", "App Issue", "Other",
]
THEME_COLORS = dict(zip(
    THEMES,
    ["#A66BE8", "#E36BB5", "#6C7BF2", "#F2A65A", "#2FB8A0", "#4FB3E8", "#9A94B3"],
))
SENTIMENT_COLORS = {
    "positive": "#1F9D6E",
    "neutral": "#7C7799",
    "negative": "#D6455D",
}
ACTIONS = {
    "Late Delivery": "Review delivery time estimates and rider allocation during peak hours.",
    "Cold Food": "Check packaging, insulation, and the handoff time between kitchen and rider.",
    "Wrong Item": "Add an order check at packing and confirm modifiers before dispatch.",
    "Rude Staff": "Follow up with the outlet or rider and record the feedback for training.",
    "Price": "Compare menu prices and delivery fees, and make current offers easier to see.",
    "App Issue": "Send the crash and checkout errors to engineering with timestamps.",
    "Other": "Read a sample of these reviews to find themes the classifier does not cover yet.",
}
SAMPLES = {
    "Late and cold": "My order arrived an hour late and the food was completely cold.",
    "Wrong item": "They delivered the wrong item and I had to wait again for a replacement.",
    "Happy customer": "Fast delivery and really polite staff. Loved the meal!",
    "App problem": "The app kept crashing at checkout and charged me twice.",
}
COLUMN_CANDIDATES = {
    "text": ["text", "review", "review_text"],
    "date": ["date", "review_date", "created_at"],
    "theme": ["theme", "predicted_theme"],
    "sentiment": ["sentiment", "predicted_sentiment"],
}

# --------------------------------------------------
# SIDEBAR BRAND + THEME
# --------------------------------------------------

st.sidebar.markdown("## ✦ ServeInsight")
st.sidebar.caption("Customer feedback intelligence")

mode = st.sidebar.radio("Appearance", ["Light", "Dark"], horizontal=True)

if mode == "Dark":
    T = dict(
        bg="#111323", panel="#1B1F38", text="#F3F1FC", muted="#A3A2BC",
        border="#2F3350", accent_text="#C9A2F5", chip_bg="#262A4A",
        hero="linear-gradient(120deg, #2C2253 0%, #43224F 100%)",
        hero_text="#F7F3FF", hero_sub="#C5B8DA", plotly="plotly_dark",
    )
else:
    T = dict(
        bg="#FAF8FD", panel="#FFFFFF", text="#2A2340", muted="#756F8C",
        border="#E9E3F3", accent_text="#7E3FD0", chip_bg="#F4EEFC",
        hero="linear-gradient(120deg, #EFE2FC 0%, #FCE4F1 100%)",
        hero_text="#34214A", hero_sub="#6A5779", plotly="plotly_white",
    )

ACCENT = "#A66BE8"
ACCENT_2 = "#E36BB5"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&family=DM+Sans:wght@400;500;600&display=swap');

html, body, .stApp, .stMarkdown, p, label, li, textarea, input, button {{
    font-family: 'DM Sans', sans-serif;
}}
h1, h2, h3, .hero h1, .section-heading, .kpi-value {{
    font-family: 'Bricolage Grotesque', 'DM Sans', sans-serif;
    letter-spacing: -0.02em;
}}

.stApp {{ background: {T['bg']}; color: {T['text']}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }}

h1, h2, h3, p, label, li {{ color: {T['text']}; }}
[data-testid="stCaptionContainer"] p {{ color: {T['muted']}; }}

[data-testid="stSidebar"] {{
    background: {T['panel']};
    border-right: 1px solid {T['border']};
}}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h2 {{ color: {T['text']}; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: {T['muted']}; }}

/* Brand bar */
.brandbar {{
    display: flex;
    align-items: baseline;
    gap: 14px;
    margin: 0 0 16px 4px;
}}
.brandbar .brand {{
    font-family: 'Bricolage Grotesque', 'DM Sans', sans-serif;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, {ACCENT}, {ACCENT_2});
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}}
.brandbar .tagline {{ color: {T['muted']}; font-size: 14px; }}

/* Hero */
.hero {{
    background: {T['hero']};
    border-radius: 24px;
    padding: 30px 36px;
    margin-bottom: 26px;
}}
.hero h1 {{
    font-size: 36px;
    line-height: 1.15;
    margin: 0 0 10px 0;
    padding: 0;
    color: {T['hero_text']};
}}
.hero p {{
    font-size: 16px;
    line-height: 1.5;
    margin: 0;
    max-width: 680px;
    color: {T['hero_sub']};
}}

/* Cards */
div[class*="st-key-card_"] {{
    background: {T['panel']};
    border: 1px solid {T['border']};
    border-radius: 18px;
    padding: 18px 20px 8px 20px;
}}
.kpi {{
    background: {T['panel']};
    border: 1px solid {T['border']};
    border-radius: 18px;
    padding: 20px 22px;
    min-height: 128px;
}}
.kpi-label {{
    display: flex;
    align-items: center;
    gap: 8px;
    color: {T['muted']};
    font-size: 14px;
    margin-bottom: 10px;
}}
.dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.kpi-value {{ color: {T['text']}; font-size: 32px; font-weight: 700; line-height: 1.1; }}
.kpi-note {{ color: {T['muted']}; font-size: 13px; margin-top: 8px; }}

.section-heading {{
    color: {T['text']};
    font-size: 21px;
    font-weight: 600;
    margin: 28px 0 12px 0;
}}
.action-card {{
    background: {T['panel']};
    border: 1px solid {T['border']};
    border-radius: 16px;
    padding: 18px 20px;
    height: 100%;
}}
.action-card h4 {{ margin: 0 0 4px 0; padding: 0; font-size: 17px; color: {T['text']}; }}
.action-card .meta {{ color: {T['accent_text']}; font-size: 13px; font-weight: 600; margin-bottom: 8px; }}
.action-card p {{ color: {T['muted']}; font-size: 14px; line-height: 1.5; margin: 0; }}

.pill {{
    display: inline-block;
    padding: 5px 16px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 18px;
}}
.chip {{
    display: inline-block;
    padding: 6px 14px;
    margin: 0 8px 8px 0;
    border-radius: 999px;
    background: {T['chip_bg']};
    color: {T['accent_text']};
    border: 1px solid {T['border']};
    font-size: 14px;
    font-weight: 500;
}}
.step {{
    display: flex;
    gap: 16px;
    align-items: flex-start;
    background: {T['panel']};
    border: 1px solid {T['border']};
    border-radius: 16px;
    padding: 16px 20px;
    margin-bottom: 10px;
}}
.step-num {{
    flex: 0 0 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, {ACCENT}, {ACCENT_2});
    color: #FFFFFF;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}}
.step b {{ color: {T['text']}; font-size: 16px; }}
.step p {{ margin: 2px 0 0 0; color: {T['muted']}; font-size: 14px; }}
.quote {{
    background: {T['panel']};
    border: 1px solid {T['border']};
    border-radius: 14px;
    padding: 16px 18px;
    color: {T['text']};
    white-space: pre-wrap;
}}
.empty {{
    background: {T['panel']};
    border: 1px dashed {T['border']};
    border-radius: 18px;
    padding: 28px;
    color: {T['text']};
}}
.empty p {{ color: {T['muted']}; margin: 6px 0 0 0; }}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
    border-radius: 12px;
    font-weight: 600;
    padding: 10px 20px;
    border: 1px solid {T['border']};
    background: {T['panel']};
    color: {T['text']};
}}
.stButton > button:hover {{ border-color: {ACCENT}; color: {T['accent_text']}; }}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button {{
    background: linear-gradient(90deg, {ACCENT}, {ACCENT_2});
    color: #FFFFFF;
    border: 0;
}}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button:hover {{ opacity: 0.92; color: #FFFFFF; border: 0; }}
.stButton > button p, .stDownloadButton > button p {{ color: inherit; }}

/* Inputs */
div[data-baseweb="textarea"] {{ border: 1px solid {T['border']}; border-radius: 14px; }}
div[data-baseweb="textarea"], div[data-baseweb="textarea"] textarea {{
    background: {T['panel']} !important;
    color: {T['text']} !important;
}}
div[data-baseweb="select"] > div {{ background: {T['panel']}; border-color: {T['border']}; }}
span[data-baseweb="tag"] {{ background: {ACCENT} !important; color: #FFFFFF; }}
[data-testid="stFileUploaderDropzone"] {{ background: {T['panel']}; border: 1px dashed {T['border']}; }}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small {{ color: {T['muted']} !important; }}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

esc = html.escape


def find_column(data, candidates):
    for candidate in candidates:
        if candidate in data.columns:
            return candidate
    return None


def pretty_theme(value):
    if pd.isna(value):
        return "Other"
    return str(value).replace("_", " ").strip().title()


def go_to(page_name):
    st.session_state["page"] = page_name


def set_review(text):
    st.session_state["review_input"] = text


def card(key):
    """Bordered card container; falls back for older Streamlit versions."""
    try:
        return st.container(key=f"card_{key}")
    except TypeError:
        return st.container(border=True)


def kpi(label, value, note="", color=ACCENT, raw=False):
    value_html = value if raw else esc(str(value))
    st.markdown(
        f'<div class="kpi">'
        f'<div class="kpi-label"><span class="dot" style="background:{color}"></span>{esc(label)}</div>'
        f'<div class="kpi-value">{value_html}</div>'
        f'<div class="kpi-note">{esc(note)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def page_header(title, subtitle, brand=True):
    brand_html = (
        '<div class="brandbar"><span class="brand">✦ ServeInsight</span>'
        '<span class="tagline">Customer feedback intelligence</span></div>'
        if brand else ""
    )
    st.markdown(
        f'{brand_html}<div class="hero"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f'<div class="section-heading">{esc(title)}</div>', unsafe_allow_html=True)


def sentiment_pill(sentiment):
    color = SENTIMENT_COLORS.get(sentiment, "#7C7799")
    return (
        f'<span class="pill" style="background:{color}22;color:{color}">'
        f'{esc(sentiment.title())}</span>'
    )


def style_fig(fig, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=T["text"], family="DM Sans, sans-serif"),
        margin=dict(l=8, r=8, t=8, b=8),
        legend=dict(orientation="h", y=-0.15, title_text=""),
    )
    fig.update_xaxes(gridcolor=T["border"], zeroline=False, tickfont=dict(color=T["muted"]))
    fig.update_yaxes(gridcolor=T["border"], zeroline=False, tickfont=dict(color=T["text"]))
    return fig


def empty_state():
    st.markdown(
        '<div class="empty"><b>No reviews loaded yet</b>'
        '<p>Add a CSV at data/reviews.csv with a column named text, review, or review_text. '
        'Theme and sentiment are generated automatically when those columns are missing.</p></div>',
        unsafe_allow_html=True,
    )


def theme_bar(data, key):
    counts = data["theme"].value_counts().rename_axis("Theme").reset_index(name="Reviews")
    fig = px.bar(
        counts, x="Reviews", y="Theme", orientation="h",
        color="Theme", color_discrete_map=THEME_COLORS, template=T["plotly"],
    )
    fig.update_layout(showlegend=False)
    fig.update_yaxes(categoryorder="total ascending", title=None)
    fig.update_xaxes(title=None)
    st.plotly_chart(style_fig(fig), key=key)


def sentiment_donut(data, key):
    counts = data["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
    fig = px.pie(
        counts, names="Sentiment", values="Reviews", hole=0.62,
        color="Sentiment", color_discrete_map=SENTIMENT_COLORS, template=T["plotly"],
    )
    fig.update_traces(textinfo="percent", sort=False)
    st.plotly_chart(style_fig(fig), key=key)


# --------------------------------------------------
# DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    if DATA_PATH.exists():
        try:
            return pd.read_csv(DATA_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


@st.cache_data(show_spinner="Classifying reviews for the dashboard...")
def auto_classify(texts):
    results = classify(list(texts))
    return [r["theme"] for r in results], [r["sentiment"] for r in results]


def prepare(raw):
    """Standardise column names and fill missing labels with the classifier."""
    if raw.empty:
        return pd.DataFrame(), False

    out = pd.DataFrame(index=raw.index)
    for standard, candidates in COLUMN_CANDIDATES.items():
        col = find_column(raw, candidates)
        if col:
            out[standard] = raw[col]

    auto = False
    missing_labels = "theme" not in out or "sentiment" not in out
    if "text" in out and classify is not None and missing_labels:
        out = out.head(MAX_AUTO_CLASSIFY).copy()
        try:
            themes, sentiments = auto_classify(tuple(out["text"].astype(str)))
            if "theme" not in out:
                out["theme"] = themes
            if "sentiment" not in out:
                out["sentiment"] = sentiments
            auto = True
        except Exception:
            pass

    if "theme" in out:
        out["theme"] = out["theme"].map(pretty_theme)
    if "sentiment" in out:
        out["sentiment"] = out["sentiment"].astype(str).str.strip().str.lower()
    if "date" in out:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
    return out, auto


def priority_themes(data):
    """Theme counts (excluding Other), focused on negative reviews when available."""
    if data.empty or "theme" not in data:
        return pd.Series(dtype=int), 0, "reviews"
    scope, label = data, "reviews"
    if "sentiment" in data and (data["sentiment"] == "negative").any():
        scope, label = data[data["sentiment"] == "negative"], "negative reviews"
    counts = scope.loc[scope["theme"] != "Other", "theme"].value_counts()
    return counts, len(scope), label


df, auto_labelled = prepare(load_data())
has_data = not df.empty
has_theme = has_data and "theme" in df
has_sentiment = has_data and "sentiment" in df

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

page = st.sidebar.radio("Go to", PAGES, key="page")
st.sidebar.divider()
st.sidebar.caption("Built with Streamlit and scikit-learn")

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":
    counts, scope_n, scope_label = priority_themes(df)

    if has_data and not counts.empty:
        top_name = counts.index[0]
        top_share = counts.iloc[0] / scope_n * 100
    else:
        top_name, top_share = None, 0.0

    page_header(
        "ServeInsight Dashboard",
        "Turn customer feedback into actionable business insights.",
        brand=False,
    )

    if not has_data:
        empty_state()
        st.write("")
        st.button("Try the review analyzer", on_click=go_to, args=("Analyze review",))
        st.stop()

    total = len(df)
    note_total = "Labels generated by the classifier" if auto_labelled else "Loaded from data/reviews.csv"

    if has_sentiment:
        neg_n = int((df["sentiment"] == "negative").sum())
        pos_n = int((df["sentiment"] == "positive").sum())
        neg_value, neg_note = f"{neg_n / total * 100:.0f}%", f"{neg_n:,} reviews"
        pos_value, pos_note = f"{pos_n / total * 100:.0f}%", f"{pos_n:,} reviews"
    else:
        neg_value = pos_value = "Not available"
        neg_note = pos_note = "No sentiment column found"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Total reviews", f"{total:,}", note_total, ACCENT)
    with c2:
        kpi("Negative reviews", neg_value, neg_note, SENTIMENT_COLORS["negative"])
    with c3:
        kpi("Positive reviews", pos_value, pos_note, SENTIMENT_COLORS["positive"])
    with c4:
        kpi(
            "Top complaint",
            top_name or "Not available",
            f"{top_share:.0f}% of {scope_label}" if top_name else "No theme data found",
            ACCENT_2,
        )

    if has_theme or has_sentiment:
        section("Feedback at a glance")
        left, right = st.columns([1.5, 1])
        if has_theme:
            with left:
                with card("ov_theme"):
                    st.markdown("**Complaints by category**")
                    theme_bar(df, "ov_theme_chart")
        if has_sentiment:
            with right:
                with card("ov_sent"):
                    st.markdown("**Sentiment split**")
                    sentiment_donut(df, "ov_sent_chart")

    if not counts.empty:
        section("Where to act first")
        top3 = counts.head(3)
        cols = st.columns(len(top3))
        for col, (name, n) in zip(cols, top3.items()):
            with col:
                st.markdown(
                    f'<div class="action-card"><h4>{esc(name)}</h4>'
                    f'<div class="meta">{n:,} {esc(scope_label)} ({n / scope_n * 100:.0f}%)</div>'
                    f'<p>{esc(ACTIONS.get(name, ACTIONS["Other"]))}</p></div>',
                    unsafe_allow_html=True,
                )

    st.write("")
    st.button("Analyze a customer review", on_click=go_to, args=("Analyze review",))

# --------------------------------------------------
# ANALYZE REVIEW
# --------------------------------------------------

elif page == "Analyze review":
    page_header(
        "Review analyzer",
        "Paste a review to see its theme, its sentiment, and a suggested next step.",
    )

    if classify is None:
        st.error("The classifier could not be loaded. Check that reviews.py defines classify().")
        st.stop()

    tab_single, tab_batch = st.tabs(["Single review", "Batch upload"])

    with tab_single:
        st.caption("Try an example")
        sample_cols = st.columns(len(SAMPLES))
        for col, (label, sample_text) in zip(sample_cols, SAMPLES.items()):
            col.button(label, key=f"sample_{label}", on_click=set_review, args=(sample_text,))

        review = st.text_area(
            "Customer review",
            key="review_input",
            placeholder="Example: My order arrived late and the food was cold...",
            height=150,
        )

        if st.button("Analyze review", type="primary"):
            if not review.strip():
                st.warning("Enter a review first, or pick one of the examples above.")
            else:
                try:
                    with st.spinner("Analyzing customer feedback..."):
                        result = classify([review])[0]
                except Exception as error:
                    st.error(f"The classifier failed on this review: {error}")
                    st.stop()

                theme_name = pretty_theme(result["theme"])
                sentiment = str(result["sentiment"]).lower()
                confidence = result.get("confidence")
                conf_note = ""
                if isinstance(confidence, (int, float)):
                    conf_value = confidence * 100 if confidence <= 1 else confidence
                    conf_note = f"Confidence {conf_value:.0f}%"

                a, b = st.columns(2)
                with a:
                    kpi("Predicted theme", theme_name, conf_note,
                        THEME_COLORS.get(theme_name, ACCENT))
                with b:
                    kpi("Customer sentiment", sentiment_pill(sentiment), "",
                        SENTIMENT_COLORS.get(sentiment, ACCENT), raw=True)

                section("Suggested next step")
                st.markdown(
                    f'<div class="action-card"><h4>{esc(theme_name)}</h4>'
                    f'<p>{esc(ACTIONS.get(theme_name, ACTIONS["Other"]))}</p></div>',
                    unsafe_allow_html=True,
                )

                section("Submitted review")
                st.markdown(f'<div class="quote">{esc(review)}</div>', unsafe_allow_html=True)
                st.caption(
                    "Predictions come from the project's classifier. "
                    "Review them before making operational decisions."
                )

    with tab_batch:
        st.write("Upload a CSV with a review column named text, review, or review_text.")
        upload = st.file_uploader("CSV file", type="csv")

        if upload is not None:
            try:
                batch = pd.read_csv(upload)
            except Exception as error:
                st.error(f"Could not read this file: {error}")
                st.stop()

            text_column = find_column(batch, COLUMN_CANDIDATES["text"])
            if text_column is None:
                st.error("No review column found. Rename your column to text, review, or review_text.")
            else:
                if len(batch) > MAX_BATCH:
                    st.warning(f"Only the first {MAX_BATCH:,} rows were analyzed.")
                    batch = batch.head(MAX_BATCH)
                try:
                    with st.spinner(f"Analyzing {len(batch):,} reviews..."):
                        results = classify(batch[text_column].astype(str).tolist())
                except Exception as error:
                    st.error(f"The classifier failed on this file: {error}")
                    st.stop()

                batch["predicted_theme"] = [pretty_theme(r["theme"]) for r in results]
                batch["predicted_sentiment"] = [str(r["sentiment"]).lower() for r in results]

                st.success(f"Analyzed {len(batch):,} reviews.")
                st.dataframe(batch, hide_index=True)
                st.download_button(
                    "Download results",
                    batch.to_csv(index=False).encode("utf-8"),
                    file_name="classified_reviews.csv",
                    mime="text/csv",
                )

# --------------------------------------------------
# COMPLAINT ANALYTICS
# --------------------------------------------------

elif page == "Complaint analytics":
    page_header(
        "Complaint analytics",
        "Filter your reviews and see how complaints and sentiment change over time.",
    )

    if not has_data:
        empty_state()
        st.stop()
    if not (has_theme or has_sentiment):
        st.warning(
            "No theme or sentiment columns were found, and the classifier could not "
            "create them. Check your CSV column names."
        )
        st.stop()

    # Filters
    view = df
    filter_cols = st.columns(3)
    if has_sentiment:
        with filter_cols[0]:
            options = sorted(df["sentiment"].unique())
            chosen = st.multiselect("Sentiment", options, default=options)
            view = view[view["sentiment"].isin(chosen)]
    if has_theme:
        with filter_cols[1]:
            options = sorted(df["theme"].unique())
            chosen = st.multiselect("Category", options, default=options)
            view = view[view["theme"].isin(chosen)]
    if "date" in df and df["date"].notna().any():
        with filter_cols[2]:
            dmin, dmax = df["date"].min().date(), df["date"].max().date()
            picked = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
            if isinstance(picked, (tuple, list)) and len(picked) == 2:
                start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1]) + pd.Timedelta(days=1)
                view = view[(view["date"] >= start) & (view["date"] < end)]

    if view.empty:
        st.info("No reviews match these filters. Widen the selection to see charts.")
        st.stop()

    st.caption(f"Showing {len(view):,} of {len(df):,} reviews")

    section("Distribution")
    left, right = st.columns([1.5, 1])
    if has_theme:
        with left:
            with card("an_theme"):
                st.markdown("**Reviews by category**")
                theme_bar(view, "an_theme_chart")
    if has_sentiment:
        with right:
            with card("an_sent"):
                st.markdown("**Sentiment breakdown**")
                sentiment_donut(view, "an_sent_chart")

    if has_theme and has_sentiment:
        section("Sentiment within each category")
        with card("an_stack"):
            mix = view.groupby(["theme", "sentiment"]).size().reset_index(name="Reviews")
            fig = px.bar(
                mix, x="Reviews", y="theme", color="sentiment", orientation="h",
                color_discrete_map=SENTIMENT_COLORS, template=T["plotly"],
            )
            fig.update_yaxes(categoryorder="total ascending", title=None)
            fig.update_xaxes(title=None)
            st.plotly_chart(style_fig(fig, 360), key="an_stack_chart")

    dated = view.dropna(subset=["date"]) if "date" in view else pd.DataFrame()
    if not dated.empty:
        section("Review timeline")
        with card("an_time"):
            span_days = (dated["date"].max() - dated["date"].min()).days
            freq = "W" if span_days > 90 else "D"
            keys = [pd.Grouper(key="date", freq=freq)]
            if has_sentiment:
                keys.append("sentiment")
            timeline = dated.groupby(keys).size().reset_index(name="Reviews")
            fig = px.line(
                timeline, x="date", y="Reviews", markers=True,
                color="sentiment" if has_sentiment else None,
                color_discrete_map=SENTIMENT_COLORS, template=T["plotly"],
            )
            fig.update_xaxes(title=None)
            st.plotly_chart(style_fig(fig), key="an_time_chart")
            st.caption("Weekly totals" if freq == "W" else "Daily totals")

    if "text" in view:
        section("Recent reviews to read")
        table = view
        if has_sentiment and (view["sentiment"] == "negative").any():
            table = view[view["sentiment"] == "negative"]
        if "date" in table:
            table = table.sort_values("date", ascending=False)
        shown = [c for c in ["date", "theme", "sentiment", "text"] if c in table]
        st.dataframe(table[shown].head(50), hide_index=True)

    st.download_button(
        "Download filtered data",
        view.to_csv(index=False).encode("utf-8"),
        file_name="filtered_reviews.csv",
        mime="text/csv",
    )

# --------------------------------------------------
# ABOUT THE MODEL
# --------------------------------------------------

elif page == "About the model":
    page_header(
        "Model and methodology",
        "How ServeInsight turns a customer review into a theme and a sentiment.",
    )

    section("Classification pipeline")
    steps = [
        ("Review input", "The customer review text is received."),
        ("Text processing", "The text is converted into numeric features with TF-IDF."),
        ("Theme classification", "The model predicts one of seven complaint categories."),
        ("Sentiment classification", "The model predicts positive, negative, or neutral sentiment."),
        ("Results", "Structured predictions are returned for analysis."),
    ]
    for number, (title, description) in enumerate(steps, start=1):
        st.markdown(
            f'<div class="step"><div class="step-num">{number}</div>'
            f'<div><b>{esc(title)}</b><p>{esc(description)}</p></div></div>',
            unsafe_allow_html=True,
        )

    section("Complaint categories")
    st.markdown(
        "".join(f'<span class="chip">{esc(t)}</span>' for t in THEMES),
        unsafe_allow_html=True,
    )

    section("Technologies")
    tech = ["Python", "Streamlit", "Pandas", "Plotly", "scikit-learn",
            "TF-IDF", "Linear SVM", "Logistic regression"]
    st.markdown(
        "".join(f'<span class="chip">{esc(t)}</span>' for t in tech),
        unsafe_allow_html=True,
    )

    st.caption(
        "Add model performance figures here only after the final pipeline has been evaluated."
    )