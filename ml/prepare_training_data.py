from pymongo import MongoClient
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "weblogger")

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db["scrapeddatas"]

data = list(collection.find({}))

rows = []
for d in data:
    # analysis is stored under the 'analysis' key by scraper.save_to_mongo
    analysis = d.get("analysis", {})
    sentiment = analysis.get("sentiment", {}).get("score", 0)
    emotions = analysis.get("emotions", {})
    topics = analysis.get("topic_keywords", [])
    # topics may be a list of keywords or a dict of counts
    if isinstance(topics, dict):
        topic_tech = topics.get("tech", 0)
        topic_food = topics.get("food", 0)
    else:
        # list -> count occurrences
        topic_tech = sum(1 for t in topics if isinstance(t, str) and t.lower() == "tech")
        topic_food = sum(1 for t in topics if isinstance(t, str) and t.lower() == "food")
    stress = emotions.get("stress", 0)
    curiosity = emotions.get("curiosity", 0)

    # Label rule
    if stress > 0.6:
        mentality = "Stressed"
    elif curiosity > 0.5:
        mentality = "Curious"
    else:
        mentality = "Relaxed"

    row = {
        "SentimentScore": sentiment,
        "joy": emotions.get("joy", 0),
        "anger": emotions.get("anger", 0),
        "stress": stress,
        "curiosity": curiosity,
        "topic_tech": topic_tech,
        "topic_food": topic_food,
        "mentality_state": mentality
    }
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("processed_features.csv", index=False)
print("✅ Training dataset created: processed_features.csv")
