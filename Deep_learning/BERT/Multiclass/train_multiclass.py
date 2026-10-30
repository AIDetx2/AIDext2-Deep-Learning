import os
import sys
import json
import warnings
import logging
import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertTokenizer,
    BertModel,
    get_linear_schedule_with_warmup,
    logging as hf_logging,
)
from torch.optim import AdamW
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    classification_report, f1_score, accuracy_score,
)
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)
from temperature_scaller import TemperatureScaler, fit_temperature_multiclass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*Token indices sequence length.*")
logging.getLogger("transformers").setLevel(logging.ERROR)

AI_SOURCES = [
    ("deepseek_ids",        "DeepSeek"),
    ("gpt_oss",             "GPT"),
    ("llama_ids",           "LLaMA"),
    ("mistral_7b_ids",      "Mistral-7B"),
    ("mistral_nemo_ids_updated",    "Mistral-Nemo"),
]

STEM_TO_LABEL   = {stem: idx for idx, (stem, _) in enumerate(AI_SOURCES)}
CLASS_NAMES     = [display for _, display in AI_SOURCES]   # for reports/plots
NUM_CLASSES     = len(AI_SOURCES)

CONFIG = {
    "batch_size":          32,
    "use_amp":             True,
    "num_workers":         4,
    "max_length":          512,
    "epochs":              10,
    "lr":                  2e-5,
    "warmup_ratio":        0.1,
    "dropout":             0.3,
    "weight_decay":        0.01,
    "max_samples":         None,
    "model_name":          "bert-base-uncased",
    "output_dir":          "bert_models_multiclass",
    "seed":                42,
    "truncation_strategy": "head+tail",
    "head_tokens":         256,
    "num_classes":         NUM_CLASSES,
    "class_names":         CLASS_NAMES,
}

torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

os.makedirs(CONFIG["output_dir"], exist_ok=True)

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512, head_tokens=256):
        self.tail_tokens = max_length - 3 - head_tokens
        assert self.tail_tokens > 0
        self.texts       = texts
        self.labels      = labels
        self.tokenizer   = tokenizer
        self.max_length  = max_length
        self.head_tokens = head_tokens

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text  = self.texts[idx]
        label = self.labels[idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            token_ids = self.tokenizer.encode(
                text, add_special_tokens=False, truncation=False
            )

        total_real = self.head_tokens + self.tail_tokens

        if len(token_ids) <= total_real:
            encoding = self.tokenizer(
                text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids      = encoding["input_ids"].squeeze()
            attention_mask = encoding["attention_mask"].squeeze()
        else:
            head   = token_ids[:self.head_tokens]
            tail   = token_ids[-self.tail_tokens:]
            cls_id = self.tokenizer.cls_token_id
            sep_id = self.tokenizer.sep_token_id
            pad_id = self.tokenizer.pad_token_id

            ids     = [cls_id] + head + [sep_id] + tail + [sep_id]
            pad_len = self.max_length - len(ids)
            ids     = ids + [pad_id] * pad_len
            mask    = [1] * (self.max_length - pad_len) + [0] * pad_len

            input_ids      = torch.tensor(ids,  dtype=torch.long)
            attention_mask = torch.tensor(mask, dtype=torch.long)

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "label":          torch.tensor(label, dtype=torch.long),
        }

class MulticlassClassifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout=0.3):
        super().__init__()
        self.bert     = BertModel.from_pretrained(model_name)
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
        return self.fc2(x)

def save_model(model, tokenizer, temp_scaler, config, base_dir):
    out = os.path.join(base_dir, "saved_model_multiclass_final")
    os.makedirs(out, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(out, "weights.pt"))
    tokenizer.save_pretrained(out)

    meta = {
        "model_name":          config["model_name"],
        "dropout":             config["dropout"],
        "max_length":          config["max_length"],
        "truncation_strategy": config["truncation_strategy"],
        "head_tokens":         config["head_tokens"],
        "tail_tokens":         config["max_length"] - 3 - config["head_tokens"],
        "num_classes":         config["num_classes"],
        "class_names":         config["class_names"],
        "temp_weight":         temp_scaler.temperature.item(),
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Model saved -> {out}")
    return out


def load_model(saved_dir, device):
    with open(os.path.join(saved_dir, "meta.json")) as f:
        meta = json.load(f)

    tokenizer = BertTokenizer.from_pretrained(saved_dir)
    model     = MulticlassClassifier(
        meta["model_name"], meta["num_classes"], meta["dropout"]
    )
    model.load_state_dict(
        torch.load(os.path.join(saved_dir, "weights.pt"), map_location=device)
    )
    model.eval().to(device)

    temp_scaler = TemperatureScaler()
    temp_scaler.temperature = nn.Parameter(torch.tensor([meta["temp_weight"]]))
    temp_scaler = temp_scaler.to(device)

    return model, tokenizer, temp_scaler, meta

def _tokenize_head_tail(text, tokenizer, max_length, head_tokens):
    tail_tokens = max_length - 3 - head_tokens
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        token_ids = tokenizer.encode(
            text, add_special_tokens=False, truncation=False
        )

    if len(token_ids) <= head_tokens + tail_tokens:
        return tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=max_length, padding=True,
        )

    head   = token_ids[:head_tokens]
    tail   = token_ids[-tail_tokens:]
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id

    ids     = [cls_id] + head + [sep_id] + tail + [sep_id]
    pad_len = max_length - len(ids)
    ids     = ids + [pad_id] * pad_len
    mask    = [1] * (max_length - pad_len) + [0] * pad_len

    return {
        "input_ids":      torch.tensor([ids],  dtype=torch.long),
        "attention_mask": torch.tensor([mask], dtype=torch.long),
    }


def predict(model, tokenizer, temp_scaler, meta, text, device):
    model.eval()
    enc = _tokenize_head_tail(
        text, tokenizer, meta["max_length"], meta["head_tokens"]
    )
    with torch.no_grad():
        logits = model(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
        )
        logits = logits / temp_scaler.temperature.clamp(min=1e-3)
        probs  = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()

    predicted_idx  = int(np.argmax(probs))
    predicted_name = meta["class_names"][predicted_idx]

    return {
        "label":       predicted_idx,
        "prediction":  predicted_name,
        "probability": round(float(probs[predicted_idx]), 4),
        "all_probs":   {
            name: round(float(p), 4)
            for name, p in zip(meta["class_names"], probs)
        },
    }

def load_jsonl_ai(path, label, stem):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append({
                "text":   obj["text"],
                "label":  label,
                "doc_id": f"{stem}_{obj['doc_id']}",
            })
    return pd.DataFrame(records)


AI_DIR = "../../Dataset/AI_final"
ai_files = [
    os.path.join(AI_DIR, "deepseek_ids.jsonl"),
    os.path.join(AI_DIR, "gpt_oss.jsonl"),
    os.path.join(AI_DIR, "llama_ids.jsonl"),
    os.path.join(AI_DIR, "mistral_7b_ids.jsonl"),
    os.path.join(AI_DIR, "mistral_nemo_ids_updated.jsonl"),
]

print("Loading data...")
df_parts = []
for path in ai_files:
    if not os.path.exists(path):
        print(f"[WARNING] {path} not found — skipping")
        continue

    stem  = os.path.splitext(os.path.basename(path))[0]

    if stem not in STEM_TO_LABEL:
        raise ValueError(
            f"Filename stem '{stem}' not found in STEM_TO_LABEL.\n"
            f"Known stems: {list(STEM_TO_LABEL.keys())}\n"
            f"Check that AI_SOURCES matches your actual filenames."
        )

    label   = STEM_TO_LABEL[stem]
    df_part = load_jsonl_ai(path, label, stem)
    print(f"  {stem}: {len(df_part)} blocks "
          f"| {df_part['doc_id'].nunique()} unique documents "
          f"| label={label} ({CLASS_NAMES[label]})")
    df_parts.append(df_part)

df_all = pd.concat(df_parts, ignore_index=True)
df_all = df_all.sample(frac=1, random_state=CONFIG["seed"]).reset_index(drop=True)

if CONFIG["max_samples"] and len(df_all) > CONFIG["max_samples"]:
    per_class = CONFIG["max_samples"] // NUM_CLASSES
    df_all = pd.concat([
        df_all[df_all["label"] == i].sample(
            min(per_class, (df_all["label"] == i).sum()), random_state=42
        )
        for i in range(NUM_CLASSES)
    ], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Capped to {len(df_all)} samples")

print(f"\nTotal: {len(df_all)} blocks | {df_all['doc_id'].nunique()} unique documents")
print("Distribution (label: count):",
      df_all["label"].value_counts().sort_index().to_dict())
print("Label → class:", {i: CLASS_NAMES[i] for i in range(NUM_CLASSES)})


groups    = df_all["doc_id"].values
gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
train_idx, temp_idx = next(gss_outer.split(df_all, df_all["label"], groups))

df_train = df_all.iloc[train_idx].reset_index(drop=True)
df_temp  = df_all.iloc[temp_idx].reset_index(drop=True)

groups_temp = df_temp["doc_id"].values
gss_inner   = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
val_idx, test_idx = next(gss_inner.split(df_temp, df_temp["label"], groups_temp))

df_val  = df_temp.iloc[val_idx].reset_index(drop=True)
df_test = df_temp.iloc[test_idx].reset_index(drop=True)

train_ids = set(df_train["doc_id"])
val_ids   = set(df_val["doc_id"])
test_ids  = set(df_test["doc_id"])
assert len(train_ids & val_ids)  == 0, "Leakage: train ∩ val"
assert len(train_ids & test_ids) == 0, "Leakage: train ∩ test"
assert len(val_ids   & test_ids) == 0, "Leakage: val ∩ test"
print("\nNo doc_id leakage detected.")
print(f"Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")

X_train, y_train = df_train["text"].tolist(), df_train["label"].tolist()
X_val,   y_val   = df_val["text"].tolist(),   df_val["label"].tolist()
X_test,  y_test  = df_test["text"].tolist(),  df_test["label"].tolist()

test_texts_path = os.path.join(
    CONFIG["output_dir"],
    "features_multiclass_final_with_text.csv"
)

df_test[["text", "label", "doc_id"]].to_csv(
    test_texts_path,
    index=False
)

print(f"Test texts saved -> {test_texts_path}")

tokenizer = BertTokenizer.from_pretrained(CONFIG["model_name"])

train_dataset = TextDataset(X_train, y_train, tokenizer,
                            CONFIG["max_length"], CONFIG["head_tokens"])
val_dataset   = TextDataset(X_val,   y_val,   tokenizer,
                            CONFIG["max_length"], CONFIG["head_tokens"])
test_dataset  = TextDataset(X_test,  y_test,  tokenizer,
                            CONFIG["max_length"], CONFIG["head_tokens"])
train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"],
                          shuffle=True,  num_workers=CONFIG["num_workers"])
val_loader   = DataLoader(val_dataset,   batch_size=CONFIG["batch_size"],
                          shuffle=False, num_workers=CONFIG["num_workers"])
test_loader  = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"],
                          shuffle=False, num_workers=CONFIG["num_workers"])

model     = MulticlassClassifier(
    CONFIG["model_name"], CONFIG["num_classes"], CONFIG["dropout"]
).to(device)
optimizer = AdamW(model.parameters(), lr=CONFIG["lr"],
                  weight_decay=CONFIG["weight_decay"])
criterion = nn.CrossEntropyLoss()

total_steps  = len(train_loader) * CONFIG["epochs"]
warmup_steps = int(total_steps * CONFIG["warmup_ratio"])
scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

amp_scaler = (torch.amp.GradScaler("cuda")
              if CONFIG["use_amp"] and device.type == "cuda" else None)

def train_epoch(model, loader, optimizer, scheduler, criterion, amp_scaler):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        optimizer.zero_grad()

        if amp_scaler:
            with torch.amp.autocast("cuda"):
                logits = model(input_ids, attention_mask)
                loss   = criterion(logits, labels)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp_scaler.step(optimizer)
            amp_scaler.update()
        else:
            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.item()

        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    f1       = f1_score(all_labels, all_preds, average="macro")
    acc      = accuracy_score(all_labels, all_preds)
    return avg_loss, f1, acc


def evaluate(model, loader, criterion, temp_scaler=None):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            total_loss += loss.item()

            if temp_scaler:
                logits = logits / temp_scaler.temperature.clamp(min=1e-3)

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    f1       = f1_score(all_labels, all_preds, average="macro")
    acc      = accuracy_score(all_labels, all_preds)
    return avg_loss, f1, acc, np.array(all_preds), np.array(all_labels)


def plot_results(test_labels, test_preds, out_dir):
    report    = classification_report(
        test_labels, test_preds,
        target_names=CLASS_NAMES, output_dict=True,
    )
    f1_scores = [report[c]["f1-score"] for c in CLASS_NAMES]

    plt.figure(figsize=(8, 4))
    bars = plt.bar(CLASS_NAMES, f1_scores, color="steelblue", edgecolor="white")
    plt.ylim(0, 1.05)
    plt.ylabel("F1 score")
    plt.title("Per-class F1 score (test set)")
    for bar, score in zip(bars, f1_scores):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f"{score:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    path = os.path.join(out_dir, "per_class_f1.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Per-class F1 chart saved -> {path}")

best_val_f1      = 0
best_epoch       = 0
patience         = 3
patience_counter = 0

tail_tokens = CONFIG["max_length"] - 3 - CONFIG["head_tokens"]
print(f"\n── Training  [multiclass  classes={NUM_CLASSES}  "
      f"strategy={CONFIG['truncation_strategy']}  "
      f"head={CONFIG['head_tokens']}  tail={tail_tokens}] ──")

training_start_time = time.perf_counter()
for epoch in range(1, CONFIG["epochs"] + 1):
    print(f"\nEpoch {epoch}/{CONFIG['epochs']}")

    train_loss, train_f1, train_acc = train_epoch(
        model, train_loader, optimizer, scheduler, criterion, amp_scaler
    )
    val_loss, val_f1, val_acc, _, _ = evaluate(model, val_loader, criterion)

    print(f"  Train — Loss: {train_loss:.4f}  Macro-F1: {train_f1:.4f}  Acc: {train_acc:.4f}")
    print(f"  Val   — Loss: {val_loss:.4f}  Macro-F1: {val_f1:.4f}  Acc: {val_acc:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch  = epoch
        torch.save(
            model.state_dict(),
            os.path.join(CONFIG["output_dir"], "_best_weights_tmp.pt"),
        )
        print(f"  ✓ Checkpoint saved (val macro-F1: {val_f1:.4f})")
        patience_counter = 0
    else:
        patience_counter += 1
        print(f"  No improvement ({patience_counter}/{patience})")
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break


training_end_time = time.perf_counter()
training_time_seconds = training_end_time - training_start_time
training_time_minutes = training_time_seconds / 60
training_time_hours = training_time_minutes / 60

print("\n── Training Time ────────────────────────────────────")
print(f"Training time: {training_time_seconds:.2f} seconds")
print(f"Training time: {training_time_minutes:.2f} minutes")
print(f"Training time: {training_time_hours:.2f} hours")

print(f"\n── Test Evaluation (best model from epoch {best_epoch}) ──")
model.load_state_dict(
    torch.load(
        os.path.join(CONFIG["output_dir"], "_best_weights_tmp.pt"),
        map_location=device,
    )
)

temp_scaler = fit_temperature_multiclass(model, val_loader)

test_loss, test_f1, test_acc, test_preds, test_labels = evaluate(
    model, test_loader, criterion, temp_scaler=temp_scaler
)
plot_results(test_labels, test_preds, CONFIG["output_dir"])

print(f"Test — Loss: {test_loss:.4f}  Macro-F1: {test_f1:.4f}  Acc: {test_acc:.4f}")
print(classification_report(test_labels, test_preds, target_names=CLASS_NAMES))

results = {
    "best_epoch":          best_epoch,
    "best_val_f1":         float(best_val_f1),
    "test_f1_macro":       float(test_f1),
    "test_acc":            float(test_acc),
    "training_time_seconds": float(training_time_seconds),
    "training_time_minutes": float(training_time_minutes),
    "training_time_hours": float(training_time_hours),
    "truncation_strategy": CONFIG["truncation_strategy"],
    "head_tokens":         CONFIG["head_tokens"],
    "tail_tokens":         tail_tokens,
    "class_names":         CLASS_NAMES,
    "stem_to_label":       STEM_TO_LABEL,
    "config":              CONFIG,
}
with open(os.path.join(CONFIG["output_dir"], "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"Results saved -> {CONFIG['output_dir']}/results.json")

print("\n── Saving model ─────────────────────────────────────")
saved_dir = save_model(model, tokenizer, temp_scaler, CONFIG, CONFIG["output_dir"])

tmp = os.path.join(CONFIG["output_dir"], "_best_weights_tmp.pt")
if os.path.exists(tmp):
    os.remove(tmp)

print(f"\nDone. Model saved at: {saved_dir}")