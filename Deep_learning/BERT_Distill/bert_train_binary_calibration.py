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
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_recall_curve, auc
from Deep_learning.Bert_Distill.bert_dataset import TextDataset
import matplotlib.pyplot as plt
from Deep_learning.Bert_Distill.temeprature_scaller import TemperatureScaler

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    # ── Change these based on environment ──
    "batch_size":       32,    # A6000: 32-64 | Local CPU/small GPU: 8-16
    "use_amp":          True,  # A6000: True  | Local CPU: False
    "num_workers":      4,     # A6000: 4     | Local : 0
    # ── Same for both ──
    "max_length":       512,
    "epochs":           10,
    "lr":               2e-5,
    "warmup_ratio":     0.1,
    "dropout":          0.3,
    "weight_decay":     0.01,
    "max_samples":      50_000,   #change for full dataset run
    "model_name":       "distilbert-base-uncased",
    "output_dir":       "bert_models_binary",
    "seed":             42,
}

# ── Reproducibility ───────────────────────────────────────────────────────────
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

os.makedirs(CONFIG["output_dir"], exist_ok=True)

# ── Model definition ──────────────────────────────────────────────────────────
class BinaryClassifier(nn.Module):
    def __init__(self, model_name, dropout=0.3):
        super().__init__()
        self.bert    = DistilBertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.fc1     = nn.Linear(768, 256)
        self.relu    = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.fc2     = nn.Linear(256, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls     = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        x       = self.dropout(cls)
        x       = self.fc1(x)
        x       = self.relu(x)
        x       = self.dropout2(x)
        return self.fc2(x).squeeze(-1)  # raw logits

# ── Data loading ──────────────────────────────────────────────────────────────
def load_jsonl(path, label):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append({"text": obj["text"], "label": label})
    return pd.DataFrame(records)

print("Loading data...")
df_human = load_jsonl("human_corpus_final.jsonl", label=0)
print(f"Human: {len(df_human)}")

AI_DIR = "Dataset"
ai_files = [
    os.path.join(AI_DIR, "llama.jsonl"),
    os.path.join(AI_DIR, "gpt_oss.jsonl"),
    os.path.join(AI_DIR, "deepseek.jsonl"),
]
df_ai_parts = []
for path in ai_files:
    if not os.path.exists(path):
        print(f"[WARNING] {path} not found")
        continue
    df_part = load_jsonl(path, label=1)
    print(f"  {path}: {len(df_part)}")
    df_ai_parts.append(df_part)

df_ai  = pd.concat(df_ai_parts, ignore_index=True)
df_all = pd.concat([df_human, df_ai], ignore_index=True)
df_all = df_all.sample(frac=1, random_state=CONFIG["seed"]).reset_index(drop=True)

# Cap for first run
if CONFIG["max_samples"] and len(df_all) > CONFIG["max_samples"]:
    half = CONFIG["max_samples"] // 2
    df_all = pd.concat([
        df_all[df_all["label"] == 0].sample(half, random_state=42),
        df_all[df_all["label"] == 1].sample(half, random_state=42),
    ], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Capped to {len(df_all)} samples")

print(f"Total: {len(df_all)} | Distribution: {df_all['label'].value_counts().to_dict()}")

# ── 80/10/10 split ────────────────────────────────────────────────────────────
X_train, X_temp, y_train, y_temp = train_test_split(
    df_all["text"].tolist(), df_all["label"].tolist(),
    test_size=0.2, stratify=df_all["label"], random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ── Tokenizer and datasets ────────────────────────────────────────────────────
tokenizer = DistilBertTokenizer.from_pretrained(CONFIG["model_name"])

train_dataset = TextDataset(X_train, y_train, tokenizer, CONFIG["max_length"])
val_dataset   = TextDataset(X_val,   y_val,   tokenizer, CONFIG["max_length"])
test_dataset  = TextDataset(X_test,  y_test,  tokenizer, CONFIG["max_length"])

train_loader = DataLoader(
    train_dataset, batch_size=CONFIG["batch_size"],
    shuffle=True, num_workers=CONFIG["num_workers"]
)
val_loader = DataLoader(
    val_dataset, batch_size=CONFIG["batch_size"],
    shuffle=False, num_workers=CONFIG["num_workers"]
)
test_loader = DataLoader(
    test_dataset, batch_size=CONFIG["batch_size"],
    shuffle=False, num_workers=CONFIG["num_workers"]
)

# ── Model, optimizer, scheduler ───────────────────────────────────────────────
model     = BinaryClassifier(CONFIG["model_name"], CONFIG["dropout"]).to(device)
optimizer = AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
criterion = nn.BCEWithLogitsLoss()

total_steps   = len(train_loader) * CONFIG["epochs"]
warmup_steps  = int(total_steps * CONFIG["warmup_ratio"])
scheduler     = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

# Mixed precision scaler (only for GPU)
scaler = torch.cuda.amp.GradScaler() if CONFIG["use_amp"] and device.type == "cuda" else None

# ── Training functions ────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, criterion, scaler):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].float().to(device)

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

        preds = (torch.sigmoid(logits) > 0.5).long().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.long().cpu().numpy())

    avg_loss = total_loss / len(loader)
    f1       = f1_score(all_labels, all_preds)
    acc      = accuracy_score(all_labels, all_preds)
    return avg_loss, f1, acc


def evaluate(model, loader, criterion,scaler=None):
    model.eval()
    total_loss = 0

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].float().to(device)

            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            total_loss += loss.item()

            if scaler:
                logits = scaler(logits)

            probs = torch.sigmoid(logits).cpu().numpy()

            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Find best threshold
    thresholds = np.linspace(0.1, 0.9, 50)
    best_f1 = 0
    best_t  = 0.5

    for t in thresholds:
        preds = (all_probs > t).astype(int)
        f1 = f1_score(all_labels, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_t  = t

    # Final predictions using best threshold
    final_preds = (all_probs > best_t).astype(int)
    acc = accuracy_score(all_labels, final_preds)

    avg_loss = total_loss / len(loader)

    return avg_loss, best_f1, acc, final_preds, all_labels, best_t, all_probs

def plot_precision_recall(labels, probs):
    precision, recall, _ = precision_recall_curve(labels, probs)
    pr_auc = auc(recall, precision)

    plt.figure()
    plt.plot(recall, precision, label=f"AUPRC = {pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid()
    plt.show()

# ── Training loop ─────────────────────────────────────────────────────────────
best_val_f1   = 0
best_epoch    = 0
patience      = 2  # early stopping
patience_counter = 0

print("\n── Training ─────────────────────────────────────────")
for epoch in range(1, CONFIG["epochs"] + 1):
    print(f"\nEpoch {epoch}/{CONFIG['epochs']}")

    train_loss, train_f1, train_acc = train_epoch(
        model, train_loader, optimizer, scheduler, criterion, scaler
    )
    val_loss, val_f1, val_acc, _, _, val_threshold = evaluate(model, val_loader, criterion)

    print(f"  Best threshold: {val_threshold:.4f}")
    print(f"  Train — Loss: {train_loss:.4f}  F1: {train_f1:.4f}  Acc: {train_acc:.4f}")
    print(f"  Val   — Loss: {val_loss:.4f}  F1: {val_f1:.4f}  Acc: {val_acc:.4f}")

    # Save best model
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch  = epoch
        best_threshold = val_threshold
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
scaler = fit_temperature(model, val_loader)
test_loss, test_f1, test_acc, test_preds, test_labels, test_threshold,all_probs = evaluate(
    model, test_loader, criterion, scaler=scaler
)
plot_precision_recall(test_labels, np.array(all_probs))

print(f"Test — Loss: {test_loss:.4f}  F1: {test_f1:.4f}  Acc: {test_acc:.4f}")
print(classification_report(test_labels, test_preds, target_names=["Human", "AI"]))

# Save config and results
results = {
    "best_epoch": best_epoch,
    "best_val_f1": best_val_f1,
    "best_threshold": float(best_threshold),
    "test_f1": test_f1,
    "test_acc": test_acc,
    "config": CONFIG,
}
with open(os.path.join(CONFIG["output_dir"], "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {CONFIG['output_dir']}/results.json")