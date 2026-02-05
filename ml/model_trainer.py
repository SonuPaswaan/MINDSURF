# Day 8 – Machine Learning Model Trainer (Single Day Version)

import os
import pandas as pd
from pymongo import MongoClient
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime, timedelta
import joblib

# -------------------------------------------------
# 1️⃣ Connect to MongoDB
# -------------------------------------------------
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "mindsurf")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "scrapeddatas")

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

print(f"✅ Connected to MongoDB: {DB_NAME}/{COLLECTION_NAME}")

# -------------------------------------------------
# 2️⃣ Filter data for one day
# -------------------------------------------------
# You can change this to any specific date:
target_date = datetime.now().date()  # today
start = datetime.combine(target_date, datetime.min.time())
end = datetime.combine(target_date, datetime.max.time())

query = {"timestamp": {"$gte": start, "$lt": end}}
data = list(collection.find(query))

if not data:
    print(f"⚠️ No records found for {target_date}. Please collect data first.")
    exit()

print(f"✅ Loaded {len(data)} records for {target_date}")

# -------------------------------------------------
# 3️⃣ Prepare dataset
# -------------------------------------------------
rows = []
for d in data:
    sentiment = d.get("sentiment", {}).get("score", 0)
    emotions = d.get("emotions", {})
    topics = d.get("topics", {})
    stress = emotions.get("stress", 0)
    curiosity = emotions.get("curiosity", 0)

    if stress > 0.6:
        mentality = "Stressed"
    elif curiosity > 0.5:
        mentality = "Curious"
    else:
        mentality = "Relaxed"

    rows.append({
        "SentimentScore": sentiment,
        "joy": emotions.get("joy", 0),
        "anger": emotions.get("anger", 0),
        "stress": stress,
        "curiosity": curiosity,
        "topic_tech": topics.get("tech", 0),
        "topic_food": topics.get("food", 0),
        "mentality_state": mentality
    })

df = pd.DataFrame(rows)

# -------------------------------------------------
# 4️⃣ Train/Test and Model Evaluation
# -------------------------------------------------
X = df.drop(columns=["mentality_state"])
y = df["mentality_state"]

if len(df) < 5:
    print("⚠️ Not enough samples for training (need at least 5). Skipping training.")
    exit()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\n📊 Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, f"mentality_model_{target_date}.pkl")
print(f"\n✅ Model saved as mentality_model_{target_date}.pkl")

# -------------------------------------------------
# 5️⃣ Example prediction
# -------------------------------------------------
sample = pd.DataFrame([{
    "SentimentScore": 0.7,
    "joy": 0.3,
    "anger": 0.1,
    "stress": 0.2,
    "curiosity": 0.6,
    "topic_tech": 0.5,
    "topic_food": 0.3
}])

pred = model.predict(sample)[0]
print("🧠 Predicted Mentality:", pred)
