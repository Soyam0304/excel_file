import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import json
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme ────────────────────────────────────────────────────────────────────
ACCENT       = "#5B7FE6"
SUCCESS      = "#22C55E"
WARNING      = "#F59E0B"
DANGER       = "#EF4444"
SURFACE      = "#1E2130"
SURFACE2     = "#252A3D"
CHART_COLORS = [ACCENT, SUCCESS, WARNING, DANGER, "#A78BFA", "#38BDF8", "#FB7185", "#34D399"]

st.markdown(f"""
<style>
[data-testid="stAppViewContainer"]{{background:#141622;}}
[data-testid="stSidebar"]{{background:{SURFACE};}}
section[data-testid="stSidebar"] * {{color:#D1D5DB !important;}}
h1,h2,h3,h4,h5,h6,p,li,span,label{{color:#F9FAFB;}}
.stTextArea textarea{{background:{SURFACE2} !important;color:#F9FAFB !important;border:1px solid #374151 !important;border-radius:8px;}}
.stTextInput>div>div>input{{background:{SURFACE2};color:#F9FAFB;}}
.stButton>button{{background:{ACCENT};color:white !important;border:none;border-radius:8px;font-weight:600;}}
.stButton>button:hover{{background:#4369D4;}}
[data-testid="stChatMessage"]{{background:{SURFACE2};border-radius:10px;padding:12px;margin:6px 0;}}
.stDataFrame{{background:{SURFACE2};}}
.stAlert{{border-radius:10px;}}
div[data-testid="stExpander"]{{background:{SURFACE2};border-radius:10px;border:1px solid #374151;}}
</style>""", unsafe_allow_html=True)

def chart_layout(title=""):
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D1D5DB", size=12),
        title=dict(text=title, font=dict(size=14, color="#F9FAFB")),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#D1D5DB")),
        xaxis=dict(gridcolor="#2D3748", linecolor="#2D3748", tickfont=dict(color="#9CA3AF")),
        yaxis=dict(gridcolor="#2D3748", linecolor="#2D3748", tickfont=dict(color="#9CA3AF")),
    )

def kpi_card(title, value, color=ACCENT):
    return f"""
    <div style="background:{SURFACE2};border-radius:12px;padding:18px 20px;
                border-left:4px solid {color};min-height:90px;box-sizing:border-box;">
        <p style="color:#9CA3AF;font-size:0.7rem;margin:0;text-transform:uppercase;
                  letter-spacing:0.07em;font-weight:600">{title}</p>
        <p style="color:#F9FAFB;font-size:1.7rem;font-weight:700;margin:6px 0 0 0;
                  line-height:1.1">{value}</p>
    </div>"""

# ── Groq client ───────────────────────────────────────────────────────────────
@st.cache_resource
def get_groq_client(api_key: str):
    if not api_key or api_key == "your_groq_api_key_here":
        return None
    return Groq(api_key=api_key)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes, filename: str) -> pd.DataFrame:
    import io
    buf = io.BytesIO(file_bytes)
    if filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(buf)
    else:
        # Try common encodings
        for enc in ["utf-8", "latin-1", "cp1252"]:
            try:
                buf.seek(0)
                df = pd.read_csv(buf, encoding=enc)
                break
            except Exception:
                continue
    # Auto-parse date columns
    for col in df.columns:
        if df[col].dtype == object and "date" in col.lower():
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
            except Exception:
                pass
    return df

# ── Dataset schema builder ────────────────────────────────────────────────────
def build_schema(df: pd.DataFrame) -> dict:
    """Returns a structured schema dict the LLM can reason about."""
    schema = {
        "rows": len(df),
        "columns": len(df.columns),
        "column_details": {}
    }
    for col in df.columns:
        dtype = str(df[col].dtype)
        info  = {"dtype": dtype, "nulls": int(df[col].isna().sum())}

        if pd.api.types.is_numeric_dtype(df[col]):
            info["type"]  = "numeric"
            info["min"]   = round(float(df[col].min()), 3)
            info["max"]   = round(float(df[col].max()), 3)
            info["mean"]  = round(float(df[col].mean()), 3)
            info["median"]= round(float(df[col].median()), 3)
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            info["type"]  = "datetime"
            info["min"]   = str(df[col].min())
            info["max"]   = str(df[col].max())
        else:
            n_unique = df[col].nunique()
            info["type"]     = "categorical"
            info["n_unique"] = n_unique
            if n_unique <= 30:
                info["values"] = df[col].value_counts().head(15).to_dict()

        schema["column_details"][col] = info
    return schema

def schema_to_text(schema: dict) -> str:
    lines = [f"Dataset: {schema['rows']:,} rows × {schema['columns']} columns\n"]
    for col, info in schema["column_details"].items():
        if info["type"] == "numeric":
            lines.append(f"  {col} [numeric] — min:{info['min']}, max:{info['max']}, mean:{info['mean']}, median:{info['median']}")
        elif info["type"] == "datetime":
            lines.append(f"  {col} [datetime] — {info['min']} → {info['max']}")
        else:
            vals = json.dumps(info.get("values", {}))
            lines.append(f"  {col} [categorical, {info['n_unique']} unique] — top values: {vals}")
    return "\n".join(lines)

# ── LLM: generate suggested questions ────────────────────────────────────────
@st.cache_data(show_spinner=False)
def generate_suggested_questions(schema_text: str, api_key: str) -> list[str]:
    client = get_groq_client(api_key)
    if not client:
        return []

    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": """You are a data analyst. Based on the dataset schema provided,
generate exactly 12 interesting business questions a user might ask about this data.
Return ONLY a JSON array of 12 strings. No explanation, no markdown, no backticks.
Example: ["Question 1?", "Question 2?", ...]
Make questions specific to the actual column names and values in this dataset."""},
            {"role": "user", "content": f"Dataset schema:\n{schema_text}\n\nReturn 12 questions as a JSON array."}
        ],
        temperature=0.5,
        max_tokens=800,
    )

    raw = resp.choices[0].message.content.strip()
    # Strip markdown fences if present
    raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`")
    try:
        questions = json.loads(raw)
        if isinstance(questions, list):
            return [str(q) for q in questions[:12]]
    except Exception:
        # Fallback: extract lines that look like questions
        lines = [l.strip().strip('",[]') for l in raw.splitlines() if "?" in l]
        return lines[:12]
    return []

# ── LLM: generate auto insights ──────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def generate_auto_insights(schema_text: str, sample_json: str, api_key: str) -> str:
    client = get_groq_client(api_key)
    if not client:
        return ""

    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": """You are a senior data analyst.
Analyse the dataset schema and sample data, then produce exactly 6 key insights as a numbered list.
Each insight must be ONE concise sentence and include a specific number or percentage from the data.
No headers, no markdown, no preamble — just the numbered list."""},
            {"role": "user", "content": f"Schema:\n{schema_text}\n\nSample rows:\n{sample_json}"}
        ],
        temperature=0.3,
        max_tokens=600,
    )
    return resp.choices[0].message.content.strip()

# ── LLM: answer a business question ──────────────────────────────────────────
def ask_llm(question: str, df: pd.DataFrame, schema: dict, api_key: str) -> str:
    client = get_groq_client(api_key)
    if not client:
        return "No API key provided."

    schema_text = schema_to_text(schema)

    # Build a focused data snippet relevant to the question
    q_lower = question.lower()
    snippet_lines = []

    # Find columns mentioned in the question
    cols_mentioned = [c for c in df.columns if c.lower().replace("_"," ") in q_lower or c.lower() in q_lower]

    # Numeric aggregations
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if df[c].dtype == object and df[c].nunique() < 50]

    if cat_cols and num_cols:
        # Group by first relevant or first categorical, aggregate first numeric
        group_col = cols_mentioned[0] if cols_mentioned and cols_mentioned[0] in cat_cols else cat_cols[0]
        agg_col   = next((c for c in num_cols if c in cols_mentioned), num_cols[0])
        try:
            agg = df.groupby(group_col)[agg_col].agg(["mean","sum","count"]).round(2).head(15)
            snippet_lines.append(f"Aggregation of {agg_col} by {group_col}:\n{agg.to_string()}")
        except Exception:
            pass

    # Value counts of first categorical col mentioned
    for col in cols_mentioned:
        if col in cat_cols:
            vc = df[col].value_counts().head(15)
            snippet_lines.append(f"\n{col} value counts:\n{vc.to_string()}")
            break

    # Overall numeric summary
    if num_cols:
        snippet_lines.append(f"\nNumeric summary:\n{df[num_cols].describe().round(2).to_string()}")

    snippet = "\n".join(snippet_lines[:3])  # cap at 3 snippets

    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": f"""You are a senior data analyst.
Answer the user's question about this dataset with specific numbers and clear business insight.
Keep the answer to 3-6 sentences or bullet points. No code. Be direct.

=== DATASET SCHEMA ===
{schema_text}

=== RELEVANT DATA SNIPPET ===
{snippet}
"""},
            {"role": "user", "content": question}
        ],
        temperature=0.3,
        max_tokens=600,
    )
    return resp.choices[0].message.content.strip()

# ── LLM: decide what chart to draw ───────────────────────────────────────────
def llm_decide_chart(question: str, df: pd.DataFrame, schema: dict, api_key: str) -> dict | None:
    """Ask LLM to return a structured chart spec as JSON."""
    client = get_groq_client(api_key)
    if not client:
        return None

    schema_text = schema_to_text(schema)
    col_list    = list(df.columns)

    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": f"""You are a data visualisation expert.
Given a user question and a dataset schema, decide the best chart to draw.
Return ONLY a JSON object (no markdown, no backticks) with these exact keys:
{{
  "chart_type": one of ["bar","line","scatter","pie","histogram","box","area","heatmap","none"],
  "x": "column_name or null",
  "y": "column_name or null",
  "color": "column_name or null",
  "agg": one of ["count","sum","mean","median","none"],
  "top_n": integer (10 if grouping, 0 if not),
  "title": "chart title"
}}
Only use column names that exist in: {col_list}
If no chart makes sense, use chart_type "none".
Dataset schema:
{schema_text}"""},
            {"role": "user", "content": question}
        ],
        temperature=0.1,
        max_tokens=300,
    )

    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
    try:
        spec = json.loads(raw)
        return spec
    except Exception:
        return None

# ── Chart renderer from LLM spec ─────────────────────────────────────────────
def render_chart_from_spec(spec: dict, df: pd.DataFrame) -> go.Figure | None:
    if not spec or spec.get("chart_type") == "none":
        return None

    chart_type = spec.get("chart_type", "bar")
    x_col      = spec.get("x")
    y_col      = spec.get("y")
    color_col  = spec.get("color")
    agg        = spec.get("agg", "count")
    top_n      = int(spec.get("top_n", 0))
    title      = spec.get("title", "")

    # Validate columns
    valid = set(df.columns)
    x_col     = x_col     if x_col     in valid else None
    y_col     = y_col     if y_col     in valid else None
    color_col = color_col if color_col in valid else None

    try:
        # ── Prepare data ──────────────────────────────────────────────────────
        plot_df = df.copy()

        if chart_type == "histogram":
            if not x_col:
                num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                x_col = num_cols[0] if num_cols else None
            if not x_col:
                return None
            fig = px.histogram(plot_df, x=x_col, nbins=40, title=title,
                               color=color_col, color_discrete_sequence=CHART_COLORS)
            fig.update_layout(**chart_layout(title))
            return fig

        if chart_type == "box":
            fig = px.box(plot_df, x=x_col, y=y_col, color=color_col,
                         title=title, color_discrete_sequence=CHART_COLORS)
            fig.update_layout(**chart_layout(title))
            return fig

        if chart_type == "scatter":
            fig = px.scatter(plot_df, x=x_col, y=y_col, color=color_col,
                             title=title, color_discrete_sequence=CHART_COLORS,
                             opacity=0.7)
            fig.update_layout(**chart_layout(title))
            return fig

        if chart_type == "pie":
            if x_col and agg == "count":
                vc = plot_df[x_col].value_counts().head(top_n or 10)
                fig = px.pie(values=vc.values, names=vc.index, title=title,
                             color_discrete_sequence=CHART_COLORS)
            elif x_col and y_col:
                agg_df = plot_df.groupby(x_col)[y_col].sum().reset_index()
                fig = px.pie(agg_df, names=x_col, values=y_col, title=title,
                             color_discrete_sequence=CHART_COLORS)
            else:
                return None
            fig.update_layout(**chart_layout(title))
            return fig

        if chart_type == "heatmap":
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if len(num_cols) >= 2:
                corr = df[num_cols].corr().round(2)
                fig  = px.imshow(corr, text_auto=True, title=title,
                                 color_continuous_scale="RdBu_r")
                fig.update_layout(**chart_layout(title))
                return fig
            return None

        # ── Aggregated bar / line / area ──────────────────────────────────────
        if x_col and agg != "none":
            if agg == "count":
                if color_col:
                    agg_df = plot_df.groupby([x_col, color_col]).size().reset_index(name="Count")
                    y_final = "Count"
                else:
                    agg_df  = plot_df[x_col].value_counts().reset_index()
                    agg_df.columns = [x_col, "Count"]
                    y_final = "Count"
            else:
                if not y_col:
                    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                    y_col = num_cols[0] if num_cols else None
                if not y_col:
                    return None
                fn = {"sum": "sum", "mean": "mean", "median": "median"}.get(agg, "mean")
                if color_col:
                    agg_df  = plot_df.groupby([x_col, color_col])[y_col].agg(fn).reset_index()
                else:
                    agg_df  = plot_df.groupby(x_col)[y_col].agg(fn).reset_index()
                y_final = y_col

            # Top N
            if top_n and top_n > 0 and not color_col:
                agg_df = agg_df.nlargest(top_n, y_final)

            if chart_type == "bar":
                fig = px.bar(agg_df, x=x_col, y=y_final, color=color_col,
                             title=title, color_discrete_sequence=CHART_COLORS,
                             barmode="group" if color_col else "relative")
            elif chart_type == "line":
                fig = px.line(agg_df, x=x_col, y=y_final, color=color_col,
                              title=title, color_discrete_sequence=CHART_COLORS,
                              markers=True)
            elif chart_type == "area":
                fig = px.area(agg_df, x=x_col, y=y_final, color=color_col,
                              title=title, color_discrete_sequence=CHART_COLORS)
            else:
                fig = px.bar(agg_df, x=x_col, y=y_final, color=color_col,
                             title=title, color_discrete_sequence=CHART_COLORS)

            fig.update_layout(**chart_layout(title))
            if agg_df[x_col].astype(str).str.len().max() > 10:
                fig.update_layout(xaxis_tickangle=-35)
            return fig

        # Fallback: raw scatter
        if x_col and y_col:
            fig = px.scatter(plot_df, x=x_col, y=y_col, color=color_col,
                             title=title, color_discrete_sequence=CHART_COLORS)
            fig.update_layout(**chart_layout(title))
            return fig

    except Exception as e:
        st.warning(f"Chart render error: {e}")

    return None

# ── Auto KPI cards (generic) ──────────────────────────────────────────────────
def render_kpi_cards(df: pd.DataFrame):
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if df[c].dtype == object]

    cards = []
    cards.append(("Total Rows", f"{len(df):,}", ACCENT))

    if num_cols:
        # Show mean of first 3 numeric cols
        for col in num_cols[:3]:
            val = df[col].mean()
            label = f"Avg {col.replace('_',' ').title()}"
            formatted = f"{val:,.1f}" if val < 1e6 else f"{val/1e6:.2f}M"
            cards.append((label, formatted, SUCCESS if len(cards) % 2 == 0 else WARNING))

    if cat_cols:
        for col in cat_cols[:1]:
            cards.append((f"Unique {col.replace('_',' ').title()}", f"{df[col].nunique():,}", ACCENT))

    # Render in columns
    n = min(len(cards), 5)
    cols = st.columns(n)
    for i, (title, value, color) in enumerate(cards[:n]):
        cols[i].markdown(kpi_card(title, value, color), unsafe_allow_html=True)

# ── Auto overview charts (generic) ────────────────────────────────────────────
def render_overview_charts(df: pd.DataFrame, schema: dict):
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if df[c].dtype == object and df[c].nunique() <= 50]
    dt_cols  = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    charts_rendered = 0

    # 1. Time series if there's a date column + numeric
    if dt_cols and num_cols:
        dc, nc = dt_cols[0], num_cols[0]
        tmp = df.copy()
        tmp["_period"] = tmp[dc].dt.to_period("M").astype(str)
        agg = tmp.groupby("_period")[nc].sum().reset_index()
        agg.columns = [dc, nc]
        fig = px.area(agg, x=dc, y=nc,
                      title=f"{nc} Over Time (Monthly)",
                      color_discrete_sequence=[ACCENT])
        fig.update_layout(**chart_layout())
        st.plotly_chart(fig, use_container_width=True)
        charts_rendered += 1

    # 2. Value counts for up to 2 categorical columns
    row_cats = cat_cols[:2]
    if row_cats:
        cols_ui = st.columns(len(row_cats))
        for i, col in enumerate(row_cats):
            vc  = df[col].value_counts().head(10)
            fig = px.bar(x=vc.index, y=vc.values,
                         title=f"Distribution: {col.replace('_',' ').title()}",
                         color=vc.index, color_discrete_sequence=CHART_COLORS,
                         labels={"x": col, "y": "Count"})
            fig.update_traces(showlegend=False)
            fig.update_layout(**chart_layout())
            if vc.index.astype(str).str.len().max() > 10:
                fig.update_layout(xaxis_tickangle=-35)
            cols_ui[i].plotly_chart(fig, use_container_width=True)
        charts_rendered += len(row_cats)

    # 3. Histograms for numeric columns
    if num_cols:
        hist_cols = num_cols[:4]
        row_pairs = [hist_cols[i:i+2] for i in range(0, len(hist_cols), 2)]
        for pair in row_pairs:
            cols_ui = st.columns(len(pair))
            for i, col in enumerate(pair):
                fig = px.histogram(df, x=col, nbins=40,
                                   title=f"Distribution: {col.replace('_',' ').title()}",
                                   color_discrete_sequence=[ACCENT])
                fig.update_layout(**chart_layout())
                cols_ui[i].plotly_chart(fig, use_container_width=True)
            charts_rendered += len(pair)

    # 4. Correlation heatmap if 3+ numeric cols
    if len(num_cols) >= 3:
        corr = df[num_cols].corr().round(2)
        fig  = px.imshow(corr, text_auto=True,
                         title="Correlation Heatmap",
                         color_continuous_scale="RdBu_r",
                         aspect="auto")
        fig.update_layout(**chart_layout())
        st.plotly_chart(fig, use_container_width=True)
        charts_rendered += 1

    # 5. Cat × Numeric grouped bars for remaining cats
    remaining_cats = cat_cols[2:4]
    if remaining_cats and num_cols:
        cols_ui = st.columns(len(remaining_cats))
        for i, cat in enumerate(remaining_cats):
            nc  = num_cols[0]
            agg = df.groupby(cat)[nc].mean().sort_values(ascending=False).head(10).reset_index()
            fig = px.bar(agg, x=cat, y=nc,
                         title=f"Avg {nc.replace('_',' ').title()} by {cat.replace('_',' ').title()}",
                         color=cat, color_discrete_sequence=CHART_COLORS)
            fig.update_traces(showlegend=False)
            fig.update_layout(**chart_layout())
            if agg[cat].astype(str).str.len().max() > 10:
                fig.update_layout(xaxis_tickangle=-35)
            cols_ui[i].plotly_chart(fig, use_container_width=True)

    if charts_rendered == 0:
        st.info("Upload a dataset to see auto-generated charts here.")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"<h2 style='color:{ACCENT};margin-bottom:0'>🤖 AI Data Analyst</h2>",
                    unsafe_allow_html=True)
        st.caption("Upload any dataset — IPL, house prices, sales, HR, anything.")
        st.divider()

        uploaded = st.file_uploader(
            "📂 Upload CSV or Excel",
            type=["csv","xlsx","xls"],
            help="Supports any structured tabular data"
        )

        st.divider()

        api_key = st.text_input(
            "🔑 Groq API Key",
            type="password",
            value=os.getenv("GROQ_API_KEY", ""),
            help="Get a free key at console.groq.com"
        )
        if api_key:
            os.environ["GROQ_API_KEY"] = api_key

        st.divider()

        if "df" in st.session_state:
            df = st.session_state["df"]
            st.markdown(f"**Dataset loaded ✅**")
            st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
            st.caption(f"File: `{st.session_state.get('filename','')}`")

        st.divider()
        page = st.radio(
            "Navigate",
            ["🏠 Overview", "🔍 Explore", "💬 Ask AI"],
            label_visibility="collapsed"
        )
        st.divider()
        st.caption("Model: llama-3.3-70b-versatile\nProvider: Groq")

    # ── Load / keep data ──────────────────────────────────────────────────────
    if uploaded:
        file_bytes = uploaded.read()
        filename   = uploaded.name
        if st.session_state.get("filename") != filename:
            # New file — clear cache
            st.session_state.clear()
            st.session_state["filename"] = filename
        with st.spinner(f"Loading `{filename}` …"):
            df = load_data(file_bytes, filename)
        st.session_state["df"]     = df
        st.session_state["schema"] = build_schema(df)
    elif "df" in st.session_state:
        df = st.session_state["df"]
    else:
        # ── Landing page (no file yet) ────────────────────────────────────────
        st.markdown(f"""
        <div style="text-align:center;padding:60px 20px">
            <h1 style="font-size:2.8rem;color:{ACCENT}">🤖 AI Data Analyst</h1>
            <p style="color:#9CA3AF;font-size:1.1rem;max-width:560px;margin:16px auto">
                Upload <strong>any</strong> CSV or Excel file — IPL stats, house prices,
                sales data, HR records, anything — and ask questions in plain English.
            </p>
            <div style="background:{SURFACE2};border-radius:16px;padding:32px;
                        max-width:480px;margin:32px auto;border:1px dashed #374151">
                <p style="font-size:2rem;margin:0">📂</p>
                <p style="color:#6B7280;margin:8px 0 0 0">
                    Use the <strong>Upload</strong> button in the sidebar to get started
                </p>
            </div>
        </div>""", unsafe_allow_html=True)
        return

    schema = st.session_state["schema"]

    # ── Page: Overview ────────────────────────────────────────────────────────
    if page == "🏠 Overview":
        st.markdown(f"<h2>📊 {st.session_state.get('filename','Dataset')} — Overview</h2>",
                    unsafe_allow_html=True)

        render_kpi_cards(df)
        st.markdown("<br>", unsafe_allow_html=True)

        # AI Insights
        if api_key:
            st.subheader("🤖 AI Insights")
            if st.button("✨ Generate AI Insights", key="gen_insights"):
                st.session_state.pop("insights", None)   # force regenerate

            if "insights" not in st.session_state:
                if st.session_state.get("insights_requested", False) or \
                   st.session_state.get("gen_insights_clicked", False):
                    pass
                # auto-generate on first load
                with st.spinner("Generating insights …"):
                    sample = df.head(50).to_json(orient="records", default_handler=str)
                    insights = generate_auto_insights(schema_to_text(schema), sample, api_key)
                st.session_state["insights"] = insights

            if "insights" in st.session_state:
                st.info(st.session_state["insights"])

            st.divider()
        else:
            st.info("💡 Add your Groq API key in the sidebar to enable AI insights.")

        st.subheader("📈 Auto Charts")
        render_overview_charts(df, schema)

    # ── Page: Explore ─────────────────────────────────────────────────────────
    elif page == "🔍 Explore":
        st.subheader("🔍 Explore the Data")

        tab1, tab2, tab3 = st.tabs(["📋 Data Preview", "📊 Column Stats", "🔧 Custom Chart"])

        with tab1:
            rows = st.slider("Rows to show", 5, min(500, len(df)), 50)
            st.dataframe(df.head(rows), use_container_width=True, hide_index=True)

        with tab2:
            st.dataframe(df.describe(include="all").T.round(3),
                         use_container_width=True)
            st.caption(f"Null counts per column:")
            nulls = df.isna().sum().reset_index()
            nulls.columns = ["Column", "Null Count"]
            nulls["Null %"] = (nulls["Null Count"] / len(df) * 100).round(2)
            st.dataframe(nulls[nulls["Null Count"] > 0] if nulls["Null Count"].sum() > 0
                         else nulls, use_container_width=True, hide_index=True)

        with tab3:
            st.caption("Build a chart by picking columns below:")
            all_cols = list(df.columns)
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

            cc1, cc2, cc3, cc4 = st.columns(4)
            chart_t  = cc1.selectbox("Chart type", ["bar","line","scatter","histogram","pie","box","area"])
            x_sel    = cc2.selectbox("X axis", [None] + all_cols)
            y_sel    = cc3.selectbox("Y axis", [None] + num_cols)
            color_sel= cc4.selectbox("Color by", [None] + cat_cols)

            agg_type = st.selectbox("Aggregation (for bar/line/area)", ["count","sum","mean","median","none"])

            if st.button("📊 Draw Chart"):
                spec = {
                    "chart_type": chart_t,
                    "x": x_sel,
                    "y": y_sel,
                    "color": color_sel,
                    "agg": agg_type,
                    "top_n": 20,
                    "title": f"{chart_t.title()}: {x_sel or ''} vs {y_sel or ''}"
                }
                fig = render_chart_from_spec(spec, df)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Could not render this combination — try different columns.")

    # ── Page: Ask AI ──────────────────────────────────────────────────────────
    elif page == "💬 Ask AI":
        st.subheader("💬 Ask the AI Analyst")
        st.caption("Ask anything about your data in plain English. The AI reads your dataset and answers with numbers + charts.")

        if not api_key:
            st.error("Please enter your Groq API key in the sidebar.")
            st.stop()

        # ── Generate suggested questions from LLM ─────────────────────────────
        if "suggested_questions" not in st.session_state:
            with st.spinner("Generating smart questions for your dataset …"):
                st.session_state["suggested_questions"] = generate_suggested_questions(
                    schema_to_text(schema), api_key
                )

        suggestions = st.session_state.get("suggested_questions", [])

        if suggestions:
            st.markdown("**💡 Questions generated for your dataset — click to load:**")
            rows = [suggestions[i:i+3] for i in range(0, len(suggestions), 3)]
            for row in rows:
                cols = st.columns(3)
                for j, sug in enumerate(row):
                    if cols[j].button(sug, key=f"sug_{sug[:30]}", use_container_width=True):
                        st.session_state["question_box"] = sug
                        st.rerun()

        st.divider()

        # ── Question box ──────────────────────────────────────────────────────
        if "question_box" not in st.session_state:
            st.session_state["question_box"] = ""
        if "messages" not in st.session_state:
            st.session_state["messages"] = []

        user_q = st.text_area(
            "✏️ Your question",
            value=st.session_state["question_box"],
            height=90,
            placeholder="e.g. Which team won the most matches? What is the average house price by city?",
            key="question_textarea",
        )

        s1, s2, _ = st.columns([1, 1, 5])
        send_clicked  = s1.button("🚀 Send", type="primary", use_container_width=True)
        clear_clicked = s2.button("🗑️ Clear", use_container_width=True)

        if clear_clicked:
            st.session_state["messages"]     = []
            st.session_state["question_box"] = ""
            st.rerun()

        if send_clicked:
            q = user_q.strip()
            if not q:
                st.warning("Please type a question or click a suggestion above.")
            else:
                st.session_state["messages"].append({"role": "user", "content": q})

                with st.spinner("Thinking …"):
                    answer = ask_llm(q, df, schema, api_key)
                    spec   = llm_decide_chart(q, df, schema, api_key)
                    chart  = render_chart_from_spec(spec, df) if spec else None

                st.session_state["messages"].append({
                    "role": "assistant", "content": answer, "chart": chart
                })
                st.session_state["question_box"] = ""
                st.rerun()

        # ── Chat history ──────────────────────────────────────────────────────
        if st.session_state["messages"]:
            st.divider()
            for msg in reversed(st.session_state["messages"]):
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg.get("chart") is not None:
                        st.plotly_chart(msg["chart"], use_container_width=True)
        else:
            st.markdown(
                f"""<div style="background:{SURFACE2};border-radius:12px;padding:28px;
                              text-align:center;color:#6B7280;margin-top:20px;">
                    💬 Your conversation will appear here. Ask anything about your dataset.
                </div>""",
                unsafe_allow_html=True,
            )

if __name__ == "__main__":
    main()