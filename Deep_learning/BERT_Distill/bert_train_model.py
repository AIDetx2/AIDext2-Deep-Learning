import os
import json
import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    DistilBertTokenizer,
    DistilBertModel,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score, accuracy_score
from Deep_learning.Bert_Distill.bert_dataset import TextDataset
import joblib

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    # ── Change these based on environment ──
    "batch_size":       32,    # A6000: 32-64 | Local: 8-16
    "use_amp":          True,  # A6000: True  | Local CPU: False
    "num_workers":      4,     # A6000: 4     | Local Windows: 0
    # ── Same for both ──
    "max_length":       512,
    "epochs":           5,
    "lr":               2e-5,
    "warmup_ratio":     0.1,
    "dropout":          0.3,
    "weight_decay":     0.01,
    "max_samples":      30_000,  # 10k per class
    "num_classes":      3,
    "model_name":       "distilbert-base-uncased",
    "output_dir":       "bert_models_attribution",
    "seed":             42,
}

MODEL_NAME_MAP = {
    "meta-llama/Meta-Llama-3.1-8B-Instruct":    "llama",
    "openai/gpt-oss-20b":                        "gpt_oss",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "deepseek",
}

torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

os.makedirs(CONFIG["output_dir"], exist_ok=True)

# ── Model definition ──────────────────────────────────────────────────────────
class MulticlassClassifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout=0.3):
        super().__init__()
        self.bert     = DistilBertModel.from_pretrained(model_name)
        self.dropout  = nn.Dropout(dropout)
        self.fc1      = nn.Linear(768, 256)
        self.relu     = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.fc2      = nn.Linear(256, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls     = outputs.last_hidden_state[:, 0, :]
        x       = self.dropout(cls)
        x       = self.fc1(x)
        x       = self.relu(x)
        x       = self.dropout2(x)
        return self.fc2(x)  # raw logits for CrossEntropyLoss

# ── Data loading ──────────────────────────────────────────────────────────────
def load_ai_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_model   = obj.get("model", "unknown")
            class_label = MODEL_NAME_MAP.get(raw_model, raw_model)
            records.append({"text": obj["text"], "label": class_label})
    return pd.DataFrame(records)

print("Loading AI data...")
AI_DIR = "Dataset"
ai_files = [
    os.path.join(AI_DIR, "llama.jsonl"),
    os.path.join(AI_DIR, "gpt_oss.jsonl"),
    os.path.join(AI_DIR, "deepseek.jsonl"),
]

df_parts = []
for path in ai_files:
    if not os.path.exists(path):
        print(f"[WARNING] {path} not found")
        continue
    df_part = load_ai_jsonl(path)
    print(f"  {path}: {len(df_part)} — {df_part['label'].iloc[0]}")
    df_parts.append(df_part)

df_all = pd.concat(df_parts, ignore_index=True)

# Balance to smallest class
MIN_CLASS = df_all["label"].value_counts().min()
MAX_PER_CLASS = min(MIN_CLASS, CONFIG["max_samples"] // CONFIG["num_classes"])
df_all = pd.concat([
    df_all[df_all["label"] == cls].sample(MAX_PER_CLASS, random_state=42)
    for cls in df_all["label"].unique()
], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nBalanced distribution:\n{df_all['label'].value_counts()}\n")

# Encode labels
le = LabelEncoder()
df_all["label_enc"] = le.fit_transform(df_all["label"])
joblib.dump(le, os.path.join(CONFIG["output_dir"], "label_encoder.joblib"))
print(f"Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ── 80/10/10 split ────────────────────────────────────────────────────────────
X_train, X_temp, y_train, y_temp = train_test_split(
    df_all["text"].tolist(), df_all["label_enc"].tolist(),
    test_size=0.2, stratify=df_all["label_enc"], random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ── Tokenizer and datasets ────────────────────────────────────────────────────
tokenizer    = DistilBertTokenizer.from_pretrained(CONFIG["model_name"])
train_dataset = TextDataset(X_train, y_train, tokenizer, CONFIG["max_length"])
val_dataset   = TextDataset(X_val,   y_val,   tokenizer, CONFIG["max_length"])
test_dataset  = TextDataset(X_test,  y_test,  tokenizer, CONFIG["max_length"])

train_loader = DataLoader(
    train_dataset, batch_size=CONFIG["batch_size"],
    shuffle=True, num_workers=CONFIG["num_workers"]
)
val_loader  = DataLoader(val_dataset,  batch_size=CONFIG["batch_size"],
                         shuffle=False, num_workers=CONFIG["num_workers"])
test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"],
                         shuffle=False, num_workers=CONFIG["num_workers"])

# ── Model, optimizer, scheduler ───────────────────────────────────────────────
model     = MulticlassClassifier(CONFIG["model_name"], CONFIG["num_classes"],
                                  CONFIG["dropout"]).to(device)
optimizer = AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
criterion = nn.CrossEntropyLoss()

total_steps  = len(train_loader) * CONFIG["epochs"]
warmup_steps = int(total_steps * CONFIG["warmup_ratio"])
scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
scaler       = torch.cuda.amp.GradScaler() if CONFIG["use_amp"] and device.type == "cuda" else None

# ── Training functions ────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, criterion, scaler):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        optimizer.zero_grad()

        if scaler:
            with torch.cuda.amp.autocast():
                logits = model(input_ids, attention_mask)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.item()

        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    return total_loss / len(loader), f1_score(all_labels, all_preds, average="macro"), \
           accuracy_score(all_labels, all_preds)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            logits     = model(input_ids, attention_mask)
            loss       = criterion(logits, labels)
            total_loss += loss.item()

            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    return total_loss / len(loader), \
           f1_score(all_labels, all_preds, average="macro"), \
           accuracy_score(all_labels, all_preds), \
           all_preds, all_labels


# ── Training loop ─────────────────────────────────────────────────────────────
best_val_f1      = 0
best_epoch       = 0
patience         = 2
patience_counter = 0

print("\n── Training ─────────────────────────────────────────")
for epoch in range(1, CONFIG["epochs"] + 1):
    print(f"\nEpoch {epoch}/{CONFIG['epochs']}")

    train_loss, train_f1, train_acc = train_epoch(
        model, train_loader, optimizer, scheduler, criterion, scaler
    )
    val_loss, val_f1, val_acc, _, _ = evaluate(model, val_loader, criterion)

    print(f"  Train — Loss: {train_loss:.4f}  F1: {train_f1:.4f}  Acc: {train_acc:.4f}")
    print(f"  Val   — Loss: {val_loss:.4f}  F1: {val_f1:.4f}  Acc: {val_acc:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch  = epoch
        torch.save(model.state_dict(), os.path.join(CONFIG["output_dir"], "best_model.pt"))
        tokenizer.save_pretrained(CONFIG["output_dir"])
        print(f"  ✓ Best model saved (val F1: {val_f1:.4f})")
        patience_counter = 0
    else:
        patience_counter += 1
        print(f"  No improvement ({patience_counter}/{patience})")
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

# ── Final test evaluation ─────────────────────────────────────────────────────
print(f"\n── Test Evaluation (best model from epoch {best_epoch}) ──")
model.load_state_dict(torch.load(os.path.join(CONFIG["output_dir"], "best_model.pt")))
test_loss, test_f1, test_acc, test_preds, test_labels = evaluate(
    model, test_loader, criterion
)

print(f"Test — Loss: {test_loss:.4f}  F1 macro: {test_f1:.4f}  Acc: {test_acc:.4f}")
print(classification_report(test_labels, test_preds, target_names=le.classes_))

results = {
    "best_epoch": best_epoch,
    "best_val_f1": best_val_f1,
    "test_f1": test_f1,
    "test_acc": test_acc,
    "config": CONFIG,
}
with open(os.path.join(CONFIG["output_dir"], "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"Results saved to {CONFIG['output_dir']}/results.json")