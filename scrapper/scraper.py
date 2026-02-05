import requests
from bs4 import BeautifulSoup
from pymongo import MongoClient
from datetime import datetime
import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS
import re
from collections import Counter
from transformers import pipeline
import torch
import pickle

# Topic modeling (scikit-learn)
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# ---------- Load ENV ----------
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "weblogger")

CORS_origins = ["*"]
app = Flask(__name__)
CORS(app, origins=CORS_origins)

# ---------- Hugging Face Pipelines (Day 5) ----------
DEVICE = 0 if torch.cuda.is_available() else -1

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=DEVICE
)

emotion_pipeline = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=True,
    device=DEVICE
)

# Map Hugging Face emotion labels -> custom categories
EMOTION_MAP = {
    "joy": "joy",
    "anger": "anger",
    "sadness": "stress",
    "fear": "stress",
    "surprise": "curiosity",
    "love": "joy",
    "disgust": "anger"
}

# ---------- Preprocessing (Day 4) ----------
def basic_clean_and_tokenize(text, content_word_limit=200, max_tokens=50):
    words = text.split()[:content_word_limit]
    text = " ".join(words)

    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower().strip()
    tokens = [word for word in text.split() if word]

    freq = Counter(tokens)
    top_tokens = [word for word, _ in freq.most_common(max_tokens)]

    return {
        "cleaned_text": text,
        "tokens": top_tokens
    }

# ---------- Day 5: Sentiment & Emotion ----------
def analyze_sentiment_and_emotions(text):
    sentiment_result = sentiment_pipeline(text[:512])[0]
    sentiment = {
        "label": sentiment_result["label"],
        "score": float(sentiment_result["score"])
    }

    emo_raw = emotion_pipeline(text[:512])[0]
    emotion_scores = {}
    for e in emo_raw:
        mapped = EMOTION_MAP.get(e["label"].lower())
        if mapped:
            emotion_scores[mapped] = emotion_scores.get(mapped, 0) + float(e["score"])

    total = sum(emotion_scores.values()) or 1.0
    for k in emotion_scores:
        emotion_scores[k] = round(emotion_scores[k] / total, 4)

    top_emotion = max(emotion_scores, key=emotion_scores.get) if emotion_scores else None

    stress_score = round(
        emotion_scores.get("anger", 0) + emotion_scores.get("stress", 0), 4
    )

    return {
        "sentiment": sentiment,
        "emotions": emotion_scores,
        "top_emotion": top_emotion,
        "stress_score": stress_score
    }

# ---------- Day 6: Topic Modeling (LDA) ----------
MODEL_PATH = "lda_model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

def load_or_train_topic_model(texts, num_topics=5):
    """
    Train or load persistent LDA + CountVectorizer on a corpus of texts.
    """
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        lda = pickle.load(open(MODEL_PATH, "rb"))
        vectorizer = pickle.load(open(VECTORIZER_PATH, "rb"))
    else:
        vectorizer = CountVectorizer(max_features=1000, stop_words="english")
        X = vectorizer.fit_transform(texts)

        lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
        lda.fit(X)

        pickle.dump(lda, open(MODEL_PATH, "wb"))
        pickle.dump(vectorizer, open(VECTORIZER_PATH, "wb"))

    return lda, vectorizer

def extract_topic(tokens):
    if not tokens:
        return {"topic_id": None, "topic_confidence": 0, "topic_keywords": []}

    text = " ".join(tokens)

    lda, vectorizer = load_or_train_topic_model([text])  # train if not available
    X = vectorizer.transform([text])

    topic_distribution = lda.transform(X)[0]
    topic_id = int(topic_distribution.argmax())
    confidence = round(float(topic_distribution[topic_id]), 4)

    feature_names = vectorizer.get_feature_names_out()
    keywords = [feature_names[i] for i in lda.components_[topic_id].argsort()[:-6:-1]]

    return {
        "topic_id": topic_id,
        "topic_confidence": confidence,
        "topic_keywords": keywords
    }

# ---------- Scraping (Day 3) ----------
def scrape_page(url):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/115.0.0.0 Safari/537.36"
    }
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style"]):
        tag.extract()

    text = soup.get_text(separator=" ", strip=True)
    return text

# ---------- Save to Mongo ----------
def save_to_mongo(url, content, analysis):
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    collection = db["scrapeddatas"]

    collection.update_one(
        {"url": url},
        {
            "$set": {
                "url": url,
                "content": content,
                "timestamp": datetime.utcnow(),
                "analysis": analysis
            }
        },
        upsert=True
    )
    print(f"✅ Saved/Updated content + analysis from {url}")

# ---------- Flask API ----------
@app.route('/analyze_url', methods=['POST'])
def analyze_url():
    data = request.json
    url = data.get('url')

    if not url:
        return jsonify({'error': 'No URL provided'}), 400

    try:
        content = scrape_page(url)

        # Day 4 cleaning
        basic_analysis = basic_clean_and_tokenize(content)

        # Day 5 sentiment + emotion
        sent_emo = analyze_sentiment_and_emotions(basic_analysis["cleaned_text"])


        # Day 6 topic modeling
        topic_info = extract_topic(basic_analysis["tokens"])

        # Merge
        analysis = {**basic_analysis, **sent_emo, **topic_info}

        save_to_mongo(url, content, analysis)

        return jsonify({'success': True, 'url': url, 'analysis': analysis})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ---------- Run ----------
if __name__ == "__main__":
    app.run(port=8000)