import os
from transformers import AutoTokenizer, AutoModel
import torch
import joblib
import pandas as pd

MODEL_NAME = os.getenv("MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Try to mirror streamlit loader
def load_resources():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModel.from_pretrained(MODEL_NAME)
    label_encoder = joblib.load(os.path.join(os.path.dirname(__file__), "label_encoder.pkl"))

    hidden_size = base_model.config.hidden_size
    # lazy import of model class to avoid circular dependency
    from ml.streamlit_local_app import MentalityClassifier
    model = MentalityClassifier(base_model, hidden_size, len(label_encoder.classes_))
    model_path = os.path.join(os.path.dirname(__file__), "mentality_classifier.pt")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    else:
        raise FileNotFoundError(f"Model file not found at {model_path}")
    model.to(DEVICE)
    model.eval()
    return tokenizer, model, label_encoder


def predict_text(text, tokenizer, model, label_encoder, max_length=128):
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=max_length)
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    labels = label_encoder.inverse_transform(list(range(len(probs))))
    df = pd.DataFrame({
        "Label": labels,
        "Probability": probs,
        "Probability (%)": (probs * 100).round(2)
    }).sort_values("Probability", ascending=False)

    pred_label = labels[probs.argmax()]
    return pred_label, df
