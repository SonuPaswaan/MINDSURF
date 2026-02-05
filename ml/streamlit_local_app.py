# streamlit_local_app.py
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import joblib
import pandas as pd
from pymongo import MongoClient
from datetime import datetime
import os
from dotenv import load_dotenv

# -------------------- CONFIG --------------------
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "mindsurf")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "scrapeddatas")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------- MODEL CLASS --------------------
class MentalityClassifier(nn.Module):
    def __init__(self, encoder, hidden_size, num_classes):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    @staticmethod
    def mean_pooling(model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = (token_embeddings * mask).sum(1)
        counts = mask.sum(1).clamp(min=1e-9)
        return summed / counts

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        emb = MentalityClassifier.mean_pooling(out, attention_mask)
        logits = self.classifier(emb)
        return logits


# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_resources():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModel.from_pretrained(MODEL_NAME)
    label_encoder = joblib.load("label_encoder.pkl")

    hidden_size = base_model.config.hidden_size
    model = MentalityClassifier(base_model, hidden_size, len(label_encoder.classes_))
    model.load_state_dict(torch.load("mentality_classifier.pt", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return tokenizer, model, label_encoder


# -------------------- MONGO DB CONNECTION --------------------
@st.cache_resource
def get_mongo_collection():
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    return db[COLLECTION_NAME]


tokenizer, model, label_encoder = load_resources()
collection = get_mongo_collection()

# -------------------- STREAMLIT UI --------------------
st.set_page_config(page_title="MindSurf – Mentality Predictor", page_icon="🧠", layout="wide")
st.title("🧠 MindSurf – Mentality Predictor (MongoDB + Local Model)")

st.markdown("""
This dashboard pulls your browsing data from **MongoDB**,  
uses a **Transformer + PyTorch classifier**,  
and predicts your current **mentality** (Curious / Relaxed / Stressed).
""")

# -------- Fetch Data from MongoDB --------
st.sidebar.header("🔍 Select Day / Entry")

# Get unique dates from MongoDB
dates_cursor = collection.aggregate([
    {"$project": {"_id": 0, "date": {"$dateToString": {"format": "%Y-%m-%d", "date": "$timestamp"}}}},
    {"$group": {"_id": "$date"}}
])
dates = sorted([d["_id"] for d in dates_cursor if d["_id"]])

selected_date = st.sidebar.selectbox("Select Date", dates)

if selected_date:
    data_cursor = collection.find({
        "timestamp": {
            "$gte": datetime.strptime(selected_date, "%Y-%m-%d"),
            "$lt": datetime.strptime(selected_date, "%Y-%m-%d") + pd.Timedelta(days=1)
        }
    })

    data_list = list(data_cursor)
    if data_list:
        urls = [doc.get("url", "Unknown URL") for doc in data_list]
        selected_url = st.sidebar.selectbox("Select URL", urls)

        if selected_url:
            selected_doc = next((doc for doc in data_list if doc.get("url") == selected_url), None)
            if selected_doc:
                text = selected_doc.get("content", "")
                timestamp = selected_doc.get("timestamp", "")
                st.write(f"**🕓 Timestamp:** {timestamp}")
                st.write(f"**🌐 URL:** {selected_url}")

                if st.button("🔍 Predict Mentality"):
                    if not text.strip():
                        st.warning("No content available for this document.")
                    else:
                        with st.spinner("Analyzing text from MongoDB..."):
                            enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
                            input_ids = enc["input_ids"].to(DEVICE)
                            attention_mask = enc["attention_mask"].to(DEVICE)

                            with torch.no_grad():
                                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

                            labels = label_encoder.inverse_transform(list(range(len(probs))))
                            pred_label = labels[probs.argmax()]

                            df = pd.DataFrame({
                                "Label": labels,
                                "Probability": probs,
                                "Probability (%)": (probs * 100).round(2)
                            }).sort_values("Probability", ascending=False)

                        st.success(f"### 🧩 Predicted Mentality: **{pred_label}**")
                        st.write("### 📊 Probability Distribution:")
                        st.bar_chart(df.set_index("Label")["Probability"])
                        st.dataframe(df.style.highlight_max("Probability", color="lightgreen"))
    else:
        st.warning("No browsing data found for this date.")
else:
    st.info("Select a date to view entries from MongoDB.")

st.markdown("---")
st.caption("Model: sentence-transformers/all-MiniLM-L6-v2 • Framework: PyTorch + Streamlit • Source: MongoDB")
