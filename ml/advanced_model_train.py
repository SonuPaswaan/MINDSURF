# advanced_model_train.py
import pandas as pd
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import joblib
import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 16
EPOCHS = 3
MAX_LEN = 128
LR = 1e-4
DATA_CSV = "cleaned_mindsurf_data.csv"  # must contain columns 'text' and 'mentality'

# ---------- Load data ----------
if os.path.exists(DATA_CSV):
    df = pd.read_csv(DATA_CSV)
    if "text" not in df.columns or "mentality" not in df.columns:
        raise ValueError(f"{DATA_CSV} must contain columns 'text' and 'mentality'. Found: {list(df.columns)}")
    texts = df["text"].astype(str).tolist()
    labels_raw = df["mentality"].astype(str).tolist()
else:
    # Fallback: try processed_features.csv (produced by prepare_training_data.py)
    fallback = "processed_features.csv"
    if os.path.exists(fallback):
        df2 = pd.read_csv(fallback)
        if "mentality_state" in df2.columns:
            # Create synthetic text from numeric features for training as a fallback
            df2 = df2.dropna(subset=["mentality_state"])
            texts = (
                df2.apply(
                    lambda r: f"sent:{r.get('SentimentScore',0):.2f} joy:{r.get('joy',0):.2f} anger:{r.get('anger',0):.2f} stress:{r.get('stress',0):.2f} curiosity:{r.get('curiosity',0):.2f}",
                    axis=1
                ).astype(str).tolist()
            )
            labels_raw = df2["mentality_state"].astype(str).tolist()
        else:
            raise FileNotFoundError(f"Neither {DATA_CSV} nor a suitable {fallback} found or {fallback} is missing required columns.")
    else:
        raise FileNotFoundError(f"{DATA_CSV} not found and no fallback {fallback} available. Run prepare_training_data.py to create training data.")

le = LabelEncoder()
labels = le.fit_transform(labels_raw)

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# ---------- Tokenizer ----------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def collate_fn(batch):
    texts = [x[0] for x in batch]
    labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
    enc = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return enc, labels

class MindSurfDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

train_ds = MindSurfDataset(train_texts, train_labels)
test_ds = MindSurfDataset(test_texts, test_labels)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, collate_fn=collate_fn)

# ---------- Model ----------
base_model = AutoModel.from_pretrained(MODEL_NAME)
hidden_size = base_model.config.hidden_size  # e.g., 384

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
        token_embeddings = model_output.last_hidden_state  # (batch, seq_len, hidden)
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = (token_embeddings * mask).sum(1)
        counts = mask.sum(1).clamp(min=1e-9)
        return summed / counts

    def forward(self, input_ids, attention_mask):
        # freeze encoder during this training (you can set require_grad True to fine-tune)
        with torch.no_grad():
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            emb = MentalityClassifier.mean_pooling(out, attention_mask)
        logits = self.classifier(emb)
        return logits

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = len(le.classes_)
model = MentalityClassifier(base_model, hidden_size, num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

# ---------- Training ----------
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for batch_inputs, batch_labels in tqdm(train_loader, desc=f"Train epoch {epoch+1}"):
        input_ids = batch_inputs["input_ids"].to(device)
        attention_mask = batch_inputs["attention_mask"].to(device)
        labels = batch_labels.to(device)

        optimizer.zero_grad()
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS} - loss: {avg_loss:.4f}")

# ---------- Evaluation ----------
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for batch_inputs, batch_labels in test_loader:
        input_ids = batch_inputs["input_ids"].to(device)
        attention_mask = batch_inputs["attention_mask"].to(device)
        labels = batch_labels.to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
print("Test Accuracy: {:.2f}%".format(100.0 * correct / total))

# ---------- Save ----------
torch.save(model.state_dict(), "mentality_classifier.pt")
joblib.dump(le, "label_encoder.pkl")
print("Saved: mentality_classifier.pt and label_encoder.pkl")
