# Day 7 – Simple Dashboard (Streamlit + MongoDB scrapeddatas + Stress/Curiosity/Sentiment Trend)

import streamlit as st
import pandas as pd
import json
from datetime import date, datetime, timedelta
from collections import Counter
import plotly.express as px
from pymongo import MongoClient
import pymongo.errors
import os
from dotenv import load_dotenv

# ---------- Load ENV ----------
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI", "mongodb+srv://krabhaycse2024_db_user:Mindsufr7007@cluster0.xazxgrz.mongodb.net/")
DB_NAME = os.getenv("DB_NAME", "weblogger")
COLLECTION_NAME = "scrapeddatas"

# Make sure the repository root is on sys.path so `ml` package can be imported when running via Streamlit
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Optional local ML predictor (from ml/predict.py)
try:
    from ml.predict import load_resources, predict_text
    ML_AVAILABLE = True
    ML_IMPORT_ERROR = None
except Exception as _ex:
    load_resources = None
    predict_text = None
    ML_AVAILABLE = False
    ML_IMPORT_ERROR = str(_ex)

st.set_page_config(page_title="MindSurf Dashboard", layout="wide")

# ---------- DB QUERY ----------
DB_ERROR_MESSAGE = None


@st.cache_data
def get_data_for_range(start_date, end_date):
    """
    Fetch data for a date range from MongoDB (scrapeddatas).
    """
    global DB_ERROR_MESSAGE
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        db = client[DB_NAME]
        coll = db[COLLECTION_NAME]
        # force server selection to surface DNS/connection errors early
        client.admin.command('ping')
        DB_ERROR_MESSAGE = None
    except pymongo.errors.ConfigurationError as e:
        DB_ERROR_MESSAGE = (
            "MongoDB configuration error / DNS resolution failed. "
            "This usually means your network or DNS is blocking SRV lookups to MongoDB Atlas. "
            "Check your internet connection, DNS settings (try 8.8.8.8), and Atlas Network Access IP whitelist. "
            f"Details: {e}"
        )
        return pd.DataFrame([])
    except Exception as e:
        DB_ERROR_MESSAGE = f"Unable to connect to MongoDB: {e}"
        return pd.DataFrame([])

    start = datetime.combine(start_date, datetime.min.time())
    end = datetime.combine(end_date, datetime.max.time())

    docs = list(coll.find(
        {"timestamp": {"$gte": start, "$lte": end}},
        {"_id": 0, "analysis": 1, "url": 1, "timestamp": 1}
    ))
    client.close()

    rows = []
    for d in docs:
        analysis = d.get("analysis", {})
        ts = d.get("timestamp")
        rows.append({
            "url": d.get("url"),
            "timestamp": ts,
            "date": ts.date() if ts else None,
            "sentiment_score": analysis.get("sentiment", {}).get("score", 0),
            "emotions": analysis.get("emotions", {}),
            "topics": analysis.get("topic_keywords", [])
        })

    return pd.DataFrame(rows)


# ---------- Aggregations ----------
def aggregate_emotions(df):
    # Defensive: if dataframe is empty or column missing, return empty dict
    total = Counter()
    if df is None or df.empty:
        return {}
    if "emotions" not in df.columns:
        return {}
    for emo in df["emotions"].tolist():
        # skip None or non-dict entries
        if not emo:
            continue
        try:
            total.update(emo)
        except Exception:
            # ignore malformed emotion entries
            continue
    return dict(total)

def aggregate_topics(df):
    # Defensive: handle empty/missing column
    cnt = Counter()
    if df is None or df.empty:
        return cnt
    if "topics" not in df.columns:
        return cnt
    for topics in df["topics"].tolist():
        if not topics:
            continue
        try:
            cnt.update([t.lower() for t in topics])
        except Exception:
            continue
    return cnt

def compute_mentality(df, emotions_agg):
    if df.empty:
        return {"state": "No data", "confidence": 0.0, "avg_sentiment": None}

    avg_sent = float(df["sentiment_score"].astype(float).mean())
    total_em = sum(emotions_agg.values()) or 1.0
    stress = emotions_agg.get("stress", 0.0) / total_em
    curiosity = emotions_agg.get("curiosity", 0.0) / total_em

    # Rule-based classification
    if stress >= 0.6 or avg_sent <= -0.3:
        state = "Stressed"
    elif curiosity >= 0.4 and avg_sent > 0:
        state = "Curious"
    elif avg_sent >= 0.3 and stress <= 0.2:
        state = "Relaxed"
    else:
        state = "Neutral"

    # Confidence heuristic
    conf = max(0.0, min(1.0, 0.5 + 0.3 * avg_sent - 0.2 * stress + 0.1 * curiosity))

    return {
        "state": state,
        "confidence": conf,
        "avg_sentiment": avg_sent,
        "stress": stress,
        "curiosity": curiosity
    }


def predict_doc_with_rules(doc):
    """Produce a simple rule-based mentality prediction for a single document.

    Returns (label, pd.DataFrame(probabilities + diagnostics))
    """
    # Build a single-row DataFrame similar to get_data_for_range output
    sentiment_score = doc.get("analysis", {}).get("sentiment", {}).get("score", 0)
    emotions = doc.get("analysis", {}).get("emotions", {}) or {}
    topics = doc.get("analysis", {}).get("topic_keywords", []) or []

    row = {
        "url": doc.get("url"),
        "timestamp": doc.get("timestamp"),
        "date": (doc.get("timestamp").date() if doc.get("timestamp") else None),
        "sentiment_score": sentiment_score,
        "emotions": emotions,
        "topics": topics,
    }

    df = pd.DataFrame([row])
    em_agg = aggregate_emotions(df)
    mentality = compute_mentality(df, em_agg)

    state = mentality.get("state", "Neutral")
    conf = mentality.get("confidence", 0.0)

    # Make a simple probability table: predicted state gets confidence, rest share remaining
    labels = ["Stressed", "Curious", "Relaxed", "Neutral"]
    probs = []
    remaining = max(0.0, 1.0 - conf)
    other_share = remaining / (len(labels) - 1)
    for l in labels:
        probs.append(conf if l == state else other_share)

    pd_df = pd.DataFrame({
        "Label": labels,
        "Probability": probs,
        "Probability (%)": (pd.Series(probs) * 100).round(2)
    }).sort_values("Probability", ascending=False)

    return state, pd_df

# ---------- UI ----------
st.title("🧠 MindSurf — Day 7 Dashboard")

# Sidebar date selection
today = date.today()
sel_date = st.sidebar.date_input("Select Date", today)
date_str = sel_date.strftime("%Y-%m-%d")
# Compare options
st.sidebar.header("Compare")
compare_enabled = st.sidebar.checkbox("Compare with previous day(s)", value=False)
compare_days = 1
if compare_enabled:
    compare_days = st.sidebar.number_input("Days back to compare", min_value=1, max_value=30, value=1)

# Range for trend (last 7 days)
range_start = today - timedelta(days=6)
range_end = today

# Load data
df_day = get_data_for_range(sel_date, sel_date)
df_range = get_data_for_range(range_start, range_end)

# If comparison requested, load the comparison day
df_compare = None
compare_date = None
if compare_enabled:
    compare_date = sel_date - timedelta(days=compare_days)
    df_compare = get_data_for_range(compare_date, compare_date)

# ---------------- Day-level model predictions (all docs for a day) ----------------
@st.cache_resource
def get_model_cached():
    if not ML_AVAILABLE:
        return None, None, None
    try:
        return load_resources()
    except Exception as e:
        # Return None on failure; UI will fallback
        return None, None, None

def fetch_docs_for_date(target_date):
    start = datetime.combine(target_date, datetime.min.time())
    end = datetime.combine(target_date, datetime.max.time())
    try:
        client = MongoClient(MONGO_URI)
        coll = client[DB_NAME][COLLECTION_NAME]
        docs = list(coll.find({"timestamp": {"$gte": start, "$lte": end}}, {"_id": 0, "url": 1, "timestamp": 1, "content": 1, "analysis": 1}))
        client.close()
        return docs
    except Exception as e:
        st.error(f"DB error when fetching documents: {e}")
        return []

def predict_docs_for_date(target_date):
    docs = fetch_docs_for_date(target_date)
    if not docs:
        return []

    tokenizer, model_obj, label_encoder_obj = get_model_cached()
    results = []
    for d in docs:
        text = d.get("content", "") or ""
        if text.strip() and tokenizer is not None:
            try:
                pred_label, pd_df = predict_text(text, tokenizer, model_obj, label_encoder_obj)
            except Exception:
                pred_label, pd_df = predict_doc_with_rules(d)
        else:
            pred_label, pd_df = predict_doc_with_rules(d)

        top_prob = float(pd_df.iloc[0]["Probability"]) if not pd_df.empty else 0.0
        results.append({
            "url": d.get("url"),
            "timestamp": d.get("timestamp"),
            "label": pred_label,
            "top_probability": top_prob,
            "probs_df": pd_df
        })

    return results

if DB_ERROR_MESSAGE:
    st.error(DB_ERROR_MESSAGE)
    st.stop()

# Aggregations (day)
emotions_agg = aggregate_emotions(df_day)
topics_cnt = aggregate_topics(df_day)
mentality = compute_mentality(df_day, emotions_agg)
# Aggregations for compare day
if compare_enabled and df_compare is not None:
    emotions_agg_comp = aggregate_emotions(df_compare)
    topics_cnt_comp = aggregate_topics(df_compare)
    mentality_comp = compute_mentality(df_compare, emotions_agg_comp)
else:
    emotions_agg_comp = {}
    topics_cnt_comp = Counter()
    mentality_comp = {"state": "No data", "confidence": 0.0, "avg_sentiment": None}

# ---------- Pie Chart (Emotions) ----------
st.subheader(f"📊 Emotion Distribution — {date_str}")
if sum(emotions_agg.values()) == 0:
    st.info("No emotion data for this date.")
else:
    total_sum = sum(emotions_agg.values())
    emo_df = pd.DataFrame({
        "emotion": list(emotions_agg.keys()),
        "value": [v / total_sum for v in emotions_agg.values()]
    }).sort_values("value", ascending=False)
    fig = px.pie(emo_df, names="emotion", values="value", title="Emotions (%)")
    st.plotly_chart(fig, use_container_width=True)

# ---------- Bar Chart (Topics) ----------
st.subheader(f"📊 Top Topics — {date_str}")
if not topics_cnt:
    st.info("No topic data for this date.")
else:
    top = topics_cnt.most_common(12)
    top_df = pd.DataFrame(top, columns=["topic", "count"])
    fig2 = px.bar(top_df, x="topic", y="count", title="Top Topics")
    st.plotly_chart(fig2, use_container_width=True)

# ---------- Mentality State ----------
st.subheader("🧾 Daily Mentality State")
col1, col2 = st.columns(2)
with col1:
    st.markdown(f"**Selected ({date_str}) — State:** {mentality['state']} — **Confidence:** {mentality['confidence']:.0%}")
    if mentality["avg_sentiment"] is not None:
        st.write(
            f"Avg sentiment: {mentality['avg_sentiment']:.2f} | "
            f"Stress: {mentality['stress']:.2f} | "
            f"Curiosity: {mentality['curiosity']:.2f}"
        )
with col2:
    if compare_enabled:
        comp_str = compare_date.strftime("%Y-%m-%d") if compare_date else "-"
        st.markdown(f"**Compare ({comp_str}) — State:** {mentality_comp['state']} — **Confidence:** {mentality_comp['confidence']:.0%}")
        if mentality_comp.get("avg_sentiment") is not None:
            st.write(
                f"Avg sentiment: {mentality_comp['avg_sentiment']:.2f} | "
                f"Stress: {mentality_comp['stress']:.2f} | "
                f"Curiosity: {mentality_comp['curiosity']:.2f}"
            )
    else:
        st.info("Comparison not enabled.")

# ---------- Trend Chart (Last 7 Days) ----------
st.subheader("📈 Stress, Curiosity & Sentiment Trend (Last 7 Days)")
if df_range.empty:
    st.info("No data for the last 7 days.")
else:
    trend_rows = []
    for day in pd.date_range(range_start, range_end):
        df_day_i = df_range[df_range["date"] == day.date()]
        emotions_agg_i = aggregate_emotions(df_day_i)
        if not df_day_i.empty:
            total_em = sum(emotions_agg_i.values()) or 1.0
            stress = emotions_agg_i.get("stress", 0.0) / total_em
            curiosity = emotions_agg_i.get("curiosity", 0.0) / total_em
            avg_sent = float(df_day_i["sentiment_score"].astype(float).mean())
            trend_rows.append({
                "date": day.date(),
                "stress": stress,
                "curiosity": curiosity,
                "sentiment": avg_sent
            })

    if trend_rows:
        trend_df = pd.DataFrame(trend_rows)
        fig3 = px.line(
            trend_df, x="date", y=["stress", "curiosity", "sentiment"],
            markers=True, title="Stress, Curiosity & Sentiment over Time"
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No trend data available.")

# ---------- Day-level Predicted Mentality (model) ----------
st.subheader("🧠 Predicted Mentality (model) — Day-level")
if st.button("Run day-level predictions for selected date"):
    with st.spinner("Running predictions for selected date..."):
        results = predict_docs_for_date(sel_date)
        if not results:
            st.info("No documents found for selected date.")
        else:
            df_res = pd.DataFrame([{"url": r["url"], "timestamp": r["timestamp"], "label": r["label"], "top_probability": r["top_probability"]} for r in results])
            # Aggregate
            agg = df_res["label"].value_counts(normalize=True)
            agg_df = pd.DataFrame({"label": agg.index, "fraction": agg.values})
            fig = px.pie(agg_df, names="label", values="fraction", title=f"Predicted mentality distribution — {date_str}")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df_res.sort_values("top_probability", ascending=False))

            # Store in session_state for quick reuse
            st.session_state["last_day_predictions"] = results

    # compare day predictions
    if compare_enabled:
        with st.spinner("Running predictions for compare date..."):
            results_c = predict_docs_for_date(compare_date)
            if results_c:
                df_res_c = pd.DataFrame([{"url": r["url"], "timestamp": r["timestamp"], "label": r["label"], "top_probability": r["top_probability"]} for r in results_c])
                agg_c = df_res_c["label"].value_counts(normalize=True)
                agg_df_c = pd.DataFrame({"label": agg_c.index, "fraction": agg_c.values})
                figc = px.pie(agg_df_c, names="label", values="fraction", title=f"Predicted mentality distribution — {compare_date.strftime('%Y-%m-%d')}")
                st.plotly_chart(figc, use_container_width=True)
                st.dataframe(df_res_c.sort_values("top_probability", ascending=False))

# ---------- Raw Data Preview ----------
with st.expander("🔎 Raw Data (first 10 rows of selected day)"):
    if df_day.empty:
        st.write("No data found.")
    else:
        show_df = df_day.head(10).copy()
        show_df["emotions"] = show_df["emotions"].apply(lambda d: json.dumps(d))
        show_df["topics"] = show_df["topics"].apply(lambda l: ",".join(l))
        st.dataframe(show_df)

 # ---------- Dynamic Model Output Charts with clickable URL ----------
st.subheader("📊 Additional Model Outputs (Dynamic)")

if df_day.empty:
    st.info("No additional model output data for this date.")
else:
    # Flatten nested analysis dictionaries for charting
    def flatten_dict(d, parent_key='', sep='_'):
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    # Prepare dynamic dataframe
    dynamic_rows = []
    for idx, row in df_day.iterrows():
        flat_analysis = flatten_dict(row.get("analysis", {}))
        dynamic_row = {
            "URL": f"[{row.get('url')}]({row.get('url')})",  # clickable link
            "Timestamp": row.get("timestamp").strftime("%Y-%m-%d %H:%M:%S") if row.get("timestamp") else None
        }
        dynamic_row.update(flat_analysis)
        dynamic_rows.append(dynamic_row)

    df_dynamic = pd.DataFrame(dynamic_rows)

    # Show first 10 rows
    st.dataframe(df_dynamic.head(10))

    # Plot numeric columns automatically
    numeric_cols = df_dynamic.select_dtypes(include="number").columns
    for col in numeric_cols:
        st.subheader(f"{col} Trend")
        fig = px.line(df_dynamic, x="Timestamp", y=col, markers=True, title=f"{col} over Time")
        st.plotly_chart(fig, use_container_width=True)

    # Plot categorical columns automatically
    categorical_cols = [c for c in df_dynamic.select_dtypes(include="object").columns if c not in ["URL"]]
    for col in categorical_cols:
        st.subheader(f"{col} Distribution")
        counts = df_dynamic[col].value_counts()
        if not counts.empty:
            fig = px.pie(names=counts.index, values=counts.values, title=f"{col} Distribution")
            st.plotly_chart(fig, use_container_width=True)

    # ---------- Local Model Prediction (optional) ----------
    st.subheader("🧠 Local Model: Predict Mentality for a Row")
    # Let user pick one of the dynamic rows to predict (always shown)
    if df_dynamic.empty:
        st.info("No rows available to predict.")
    else:
        options = df_dynamic["URL"].tolist()
        pick = st.selectbox("Select entry (clickable URL)", options)
        # extract raw URL from markdown link [url](url)
        import re as _re
        m = _re.match(r"\[(.*)\]\((.*)\)", pick)
        picked_url = m.group(2) if m else pick

        force_model = st.checkbox("Force use model (show error if model missing)", value=False)

        if st.button("🔍 Predict Mentality (local model / fallback)"):
            # fetch original document from MongoDB by URL to ensure content
            try:
                client = MongoClient(MONGO_URI)
                db = client[DB_NAME]
                coll = db[COLLECTION_NAME]
                doc = coll.find_one({"url": picked_url})
                client.close()

                if not doc:
                    st.error("Document not found in database for the selected URL.")
                else:
                    text = doc.get("content", "") or ""
                    st.markdown("**Raw analysis (from DB):**")
                    st.write(doc.get("analysis", {}))
                    if not text.strip():
                        st.warning("No textual content available for this document.")
                    else:
                        used = "fallback"
                        pred_label = None
                        pd_df = None

                        # If user forces model, attempt model and show error if it fails
                        if force_model:
                            if not ML_AVAILABLE:
                                st.error("Model import failed at startup. Cannot force model.")
                            else:
                                try:
                                    tokenizer, model_obj, label_encoder_obj = load_resources()
                                    pred_label, pd_df = predict_text(text, tokenizer, model_obj, label_encoder_obj)
                                    used = "model"
                                except Exception as e:
                                    st.error(f"Failed to load/run model: {e}")
                                    st.info("Falling back to rule-based predictor.")
                                    pred_label, pd_df = predict_doc_with_rules(doc)
                        else:
                            # Try model if available; otherwise fallback silently
                            if ML_AVAILABLE:
                                try:
                                    tokenizer, model_obj, label_encoder_obj = load_resources()
                                    pred_label, pd_df = predict_text(text, tokenizer, model_obj, label_encoder_obj)
                                    used = "model"
                                except Exception:
                                    pred_label, pd_df = predict_doc_with_rules(doc)
                                    used = "fallback"
                            else:
                                pred_label, pd_df = predict_doc_with_rules(doc)

                        st.info(f"Predictor used: {used}")
                        if pd_df is not None:
                            st.success(f"### 🧩 Predicted Mentality: **{pred_label}**")
                            st.bar_chart(pd_df.set_index("Label")["Probability"])
                            st.write("Probability table:")
                            st.dataframe(pd_df.style.highlight_max("Probability", color="lightgreen"))
                        else:
                            st.error("No prediction data available.")
            except Exception as e:
                st.error(f"DB error when fetching document for prediction: {e}")
