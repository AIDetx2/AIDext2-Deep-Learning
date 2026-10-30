import os
import gc
import json
import random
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
    precision_recall_curve, auc,
)
from temperature_scaller import TemperatureScaler, fit_temperature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*Token indices sequence length.*")
warnings.filterwarnings("ignore", message=".*TracerWarning.*")
logging.getLogger("transformers").setLevel(logging.ERROR)

SEEDS = [42, 123, 2024]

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
    "output_dir":          "binary_dl",
    "truncation_strategy": "head+tail",
    "head_tokens":         256,
}
BASE_DIR = CONFIG["output_dir"]
os.makedirs(BASE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512, head_tokens=256):
        self.tail_tokens = max_length - 3 - head_tokens
        assert self.tail_tokens > 0, (
            f"head_tokens={head_tokens} leaves no room for tail "
            f"within max_length={max_length}"
        )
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
            encoding       = self.tokenizer(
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

class BinaryClassifier(nn.Module):
    def __init__(self, model_name, dropout=0.3):
        super().__init__()
        self.bert     = BertModel.from_pretrained(model_name)
        self.dropout  = nn.Dropout(dropout)
        self.fc1      = nn.Linear(768, 256)
        self.relu     = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.fc2      = nn.Linear(256, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls     = outputs.last_hidden_state[:, 0, :]
        x       = self.dropout(cls)
        x       = self.fc1(x)
        x       = self.relu(x)
        x       = self.dropout2(x)
        return self.fc2(x).squeeze(-1)

def save_model(model, tokenizer, temp_scaler, threshold, config, base_dir):
    out = os.path.join(base_dir, "saved_model_binary_final")
    os.makedirs(out, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(out, "weights.pt"))
    tokenizer.save_pretrained(out)

    meta = {
        "threshold":           float(threshold),
        "temp_weight":         temp_scaler.temperature.item(),
        "model_name":          config["model_name"],
        "dropout":             config["dropout"],
        "max_length":          config["max_length"],
        "truncation_strategy": config["truncation_strategy"],
        "head_tokens":         config["head_tokens"],
        "tail_tokens":         config["max_length"] - 3 - config["head_tokens"],
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Model saved -> {out}")
    return out


def load_model(saved_dir, device):
    meta_path = os.path.join(saved_dir, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)

    tokenizer = BertTokenizer.from_pretrained(saved_dir)

    model = BinaryClassifier(meta["model_name"], meta["dropout"])
    model.load_state_dict(
        torch.load(os.path.join(saved_dir, "weights.pt"), map_location=device)
    )
    model.eval().to(device)

    temp_scaler = TemperatureScaler()
    temp_scaler.temperature = nn.Parameter(
        torch.tensor([meta["temp_weight"]])
    )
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
        logits = temp_scaler(logits)
        prob   = torch.sigmoid(logits).item()

    label      = int(prob > meta["threshold"])
    prediction = "AI" if label == 1 else "Human"
    return {"label": label, "probability": round(prob, 4), "prediction": prediction}

def load_jsonl_human(path, label):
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
                "doc_id": str(obj["doc_id"]),
            })
    return pd.DataFrame(records)


def load_jsonl_ai(path, label):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append({
                "text":   obj["text"],
                "label":  label,
                "doc_id": str(obj["doc_id"]),
            })
    return pd.DataFrame(records)


print("Loading data...")
HUMAN_DIR = "../Dataset/Human"
df_human  = load_jsonl_human(
    os.path.join(HUMAN_DIR, "human_corpus_ids.jsonl"), label=0
)
print(f"Human: {len(df_human)} blocks | {df_human['doc_id'].nunique()} unique documents")

AI_DIR = "../Dataset/AI_final"
ai_files = [
    os.path.join(AI_DIR, "llama_ids.jsonl"),
    os.path.join(AI_DIR, "gpt_oss.jsonl"),
    os.path.join(AI_DIR, "deepseek_ids.jsonl"),
    os.path.join(AI_DIR, "mistral_7b_ids.jsonl"),
    os.path.join(AI_DIR, "mistral_nemo_ids_updated.jsonl"),
]
df_ai_parts = []
for path in ai_files:
    if not os.path.exists(path):
        print(f"[WARNING] {path} not found")
        continue
    df_part = load_jsonl_ai(path, label=1)
    print(f"  {os.path.basename(path)}: {len(df_part)} blocks "
          f"| {df_part['doc_id'].nunique()} documents")
    df_ai_parts.append(df_part)

df_ai      = pd.concat(df_ai_parts, ignore_index=True)
df_all_raw = pd.concat([df_human, df_ai], ignore_index=True)

tokenizer = BertTokenizer.from_pretrained(CONFIG["model_name"])

def train_epoch(model, loader, optimizer, scheduler, criterion, amp_scaler):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].float().to(device)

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

        preds = (torch.sigmoid(logits) > 0.5).long().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.long().cpu().numpy())

    avg_loss = total_loss / len(loader)
    f1       = f1_score(all_labels, all_preds)
    acc      = accuracy_score(all_labels, all_preds)
    return avg_loss, f1, acc


def evaluate(model, loader, criterion, temp_scaler=None):
    model.eval()
    total_loss = 0
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].float().to(device)

            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            total_loss += loss.item()

            if temp_scaler:
                logits = temp_scaler(logits)

            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)

    thresholds = np.linspace(0.1, 0.9, 50)
    best_f1, best_t = 0, 0.5
    for t in thresholds:
        preds = (all_probs > t).astype(int)
        f1    = f1_score(all_labels, preds)
        if f1 > best_f1:
            best_f1, best_t = f1, t

    final_preds = (all_probs > best_t).astype(int)
    acc         = accuracy_score(all_labels, final_preds)
    avg_loss    = total_loss / len(loader)
    return avg_loss, best_f1, acc, final_preds, all_labels, best_t, all_probs


def plot_precision_recall(labels, probs, out_dir):
    precision, recall, _ = precision_recall_curve(labels, probs)
    pr_auc = auc(recall, precision)
    plt.figure()
    plt.plot(recall, precision, label=f"AUPRC = {pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (head+tail)")
    plt.legend()
    plt.grid()
    path = os.path.join(out_dir, "precision_recall.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Precision-recall curve saved -> {path}")
    return float(pr_auc)

def run_experiment(seed):
    print("\n" + "=" * 70)
    print(f"  SEED = {seed}")
    print("=" * 70)

    seed_dir = os.path.join(BASE_DIR, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)

    results_path = os.path.join(seed_dir, "results.json")
    if os.path.exists(results_path):
        print(f"Seed {seed} already completed -> loading {results_path}")
        with open(results_path) as f:
            return json.load(f)

    cfg = {**CONFIG, "seed": seed, "output_dir": seed_dir}

    set_seed(seed)

    df_all = df_all_raw.sample(frac=1, random_state=seed).reset_index(drop=True)

    if cfg["max_samples"] and len(df_all) > cfg["max_samples"]:
        half = cfg["max_samples"] // 2
        df_all = pd.concat([
            df_all[df_all["label"] == 0].sample(half, random_state=seed),
            df_all[df_all["label"] == 1].sample(half, random_state=seed),
        ], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
        print(f"Capped to {len(df_all)} samples")

    print(f"Total: {len(df_all)} blocks | {df_all['doc_id'].nunique()} unique documents")
    print(f"Distribution: {df_all['label'].value_counts().to_dict()}")

    groups    = df_all["doc_id"].values
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    train_idx, temp_idx = next(gss_outer.split(df_all, df_all["label"], groups))

    df_train = df_all.iloc[train_idx].reset_index(drop=True)
    df_temp  = df_all.iloc[temp_idx].reset_index(drop=True)

    groups_temp = df_temp["doc_id"].values
    gss_inner   = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(gss_inner.split(df_temp, df_temp["label"], groups_temp))

    df_val  = df_temp.iloc[val_idx].reset_index(drop=True)
    df_test = df_temp.iloc[test_idx].reset_index(drop=True)

    train_ids = set(df_train["doc_id"])
    val_ids   = set(df_val["doc_id"])
    test_ids  = set(df_test["doc_id"])
    assert len(train_ids & val_ids)  == 0, "Leakage: train ∩ val"
    assert len(train_ids & test_ids) == 0, "Leakage: train ∩ test"
    assert len(val_ids   & test_ids) == 0, "Leakage: val ∩ test"
    print("No doc_id leakage detected.")
    print(f"Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")

    X_train, y_train = df_train["text"].tolist(), df_train["label"].tolist()
    X_val,   y_val   = df_val["text"].tolist(),   df_val["label"].tolist()
    X_test,  y_test  = df_test["text"].tolist(),  df_test["label"].tolist()

    test_texts_path = os.path.join(seed_dir, "features_binary_final_with_text.csv")
    df_test[["text", "label", "doc_id"]].to_csv(test_texts_path, index=False)
    print(f"Test texts saved -> {test_texts_path}")

    train_dataset = TextDataset(X_train, y_train, tokenizer,
                                cfg["max_length"], cfg["head_tokens"])
    val_dataset   = TextDataset(X_val,   y_val,   tokenizer,
                                cfg["max_length"], cfg["head_tokens"])
    test_dataset  = TextDataset(X_test,  y_test,  tokenizer,
                                cfg["max_length"], cfg["head_tokens"])

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"],
                              shuffle=True,  num_workers=cfg["num_workers"],
                              generator=g)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg["batch_size"],
                              shuffle=False, num_workers=cfg["num_workers"])
    test_loader  = DataLoader(test_dataset,  batch_size=cfg["batch_size"],
                              shuffle=False, num_workers=cfg["num_workers"])

    set_seed(seed)
    model     = BinaryClassifier(cfg["model_name"], cfg["dropout"]).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg["lr"],
                      weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()

    total_steps  = len(train_loader) * cfg["epochs"]
    warmup_steps = int(total_steps * cfg["warmup_ratio"])
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    amp_scaler = (torch.amp.GradScaler("cuda")
                  if cfg["use_amp"] and device.type == "cuda" else None)

    best_val_f1      = 0
    best_epoch       = 0
    best_threshold   = 0.5
    patience         = 3
    patience_counter = 0
    tmp_ckpt         = os.path.join(seed_dir, "_best_weights_tmp.pt")

    tail_tokens = cfg["max_length"] - 3 - cfg["head_tokens"]
    print(f"\n── Training  [seed {seed}  strategy: {cfg['truncation_strategy']}  "
          f"head={cfg['head_tokens']}  tail={tail_tokens}] ──")

    training_start_time = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        print(f"\nEpoch {epoch}/{cfg['epochs']}")

        train_loss, train_f1, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, amp_scaler
        )
        val_loss, val_f1, val_acc, _, _, val_threshold, _ = evaluate(
            model, val_loader, criterion
        )

        print(f"  Best threshold: {val_threshold:.4f}")
        print(f"  Train — Loss: {train_loss:.4f}  F1: {train_f1:.4f}  Acc: {train_acc:.4f}")
        print(f"  Val   — Loss: {val_loss:.4f}  F1: {val_f1:.4f}  Acc: {val_acc:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1    = val_f1
            best_epoch     = epoch
            best_threshold = val_threshold
            torch.save(model.state_dict(), tmp_ckpt)
            print(f"  ✓ Checkpoint saved (val F1: {val_f1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{patience})")
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    training_time_seconds = time.perf_counter() - training_start_time
    training_time_minutes = training_time_seconds / 60
    training_time_hours   = training_time_minutes / 60

    print("\n── Training Time ────────────────────────────────────")
    print(f"Training time: {training_time_seconds:.2f} seconds")
    print(f"Training time: {training_time_minutes:.2f} minutes")
    print(f"Training time: {training_time_hours:.2f} hours")

    print(f"\n── Test Evaluation (seed {seed}, best model from epoch {best_epoch}) ──")
    model.load_state_dict(torch.load(tmp_ckpt, map_location=device))

    temp_scaler = fit_temperature(model, val_loader)

    test_loss, test_f1, test_acc, test_preds, test_labels, test_threshold, all_probs = evaluate(
        model, test_loader, criterion, temp_scaler=temp_scaler
    )
    test_auprc = plot_precision_recall(test_labels, np.array(all_probs), seed_dir)

    print(f"Best threshold: {test_threshold:.4f}")
    print(f"Test — Loss: {test_loss:.4f}  F1: {test_f1:.4f}  Acc: {test_acc:.4f}")
    print(classification_report(test_labels, test_preds, target_names=["Human", "AI"]))

    results = {
        "seed":                  seed,
        "best_epoch":            best_epoch,
        "best_val_f1":           float(best_val_f1),
        "best_threshold":        float(best_threshold),
        "test_threshold":        float(test_threshold),
        "test_loss":             float(test_loss),
        "test_f1":               float(test_f1),
        "test_acc":              float(test_acc),
        "test_auprc":            test_auprc,
        "training_time_seconds": float(training_time_seconds),
        "training_time_minutes": float(training_time_minutes),
        "training_time_hours":   float(training_time_hours),
        "truncation_strategy":   cfg["truncation_strategy"],
        "head_tokens":           cfg["head_tokens"],
        "tail_tokens":           tail_tokens,
        "config":                cfg,
    }

    print("\n── Saving model ─────────────────────────────────────")
    saved_dir = save_model(
        model, tokenizer, temp_scaler, test_threshold, cfg, seed_dir
    )

    if os.path.exists(tmp_ckpt):
        os.remove(tmp_ckpt)

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved -> {results_path}")

    del model, m, optimizer, scheduler, amp_scaler, temp_scaler, sc
    del train_loader, val_loader, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results

all_results = [run_experiment(seed) for seed in SEEDS]

metrics = [
    "best_epoch", "best_val_f1", "test_f1", "test_acc",
    "test_auprc", "test_threshold", "training_time_minutes",
]
df_res = pd.DataFrame([{k: r.get(k) for k in ["seed"] + metrics} for r in all_results])
df_res.to_csv(os.path.join(BASE_DIR, "results_per_seed.csv"), index=False)

summary = df_res[metrics].agg(["mean", "std"]).T
summary.to_csv(os.path.join(BASE_DIR, "results_summary.csv"))
with open(os.path.join(BASE_DIR, "results_summary.json"), "w") as f:
    json.dump(
        {m: {"mean": float(summary.loc[m, "mean"]), "std": float(summary.loc[m, "std"])}
         for m in metrics} | {"seeds": SEEDS},
        f, indent=2,
    )

print("\n" + "=" * 70)
print(f"  SUMMARY OVER {len(SEEDS)} SEEDS {SEEDS}  (mean ± std)")
print("=" * 70)
print("\nPer seed:")
print(df_res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nAggregate:")
for m in metrics:
    print(f"  {m:<24} {summary.loc[m, 'mean']:>10.4f} ± {summary.loc[m, 'std']:.4f}")

print(f"\nAll outputs saved in: {BASE_DIR}/")