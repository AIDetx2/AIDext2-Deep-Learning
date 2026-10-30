"""
evaluate_binary.py
──────────────────
Loads a saved binary classifier (Human vs AI) and computes:
  - AUROC  (Area Under the ROC Curve)
  - AUPRC  (Area Under the Precision-Recall Curve)
  - F1, Accuracy, Precision, Recall at the saved threshold
  - Confusion matrix
  - ROC curve plot
  - Precision-Recall curve plot

Usage:
    python evaluate_binary.py \
        --model_dir bert_models_headtail/saved_model \
        --human_file ../../../Human/human_corpus_ids.jsonl \
        --ai_dir     ../../../AI_final
"""

import os
import json
import argparse
import warnings
import logging

import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertModel, logging as hf_logging
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve, auc,
    classification_report, confusion_matrix,
    f1_score, accuracy_score, precision_score, recall_score,
)
from temperature_scaller import TemperatureScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*Token indices sequence length.*")
logging.getLogger("transformers").setLevel(logging.ERROR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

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

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512, head_tokens=256):
        self.tail_tokens = max_length - 3 - head_tokens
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
            enc            = self.tokenizer(
                text, max_length=self.max_length,
                padding="max_length", truncation=True, return_tensors="pt",
            )
            input_ids      = enc["input_ids"].squeeze()
            attention_mask = enc["attention_mask"].squeeze()
        else:
            head   = token_ids[:self.head_tokens]
            tail   = token_ids[-self.tail_tokens:]
            cls_id = self.tokenizer.cls_token_id
            sep_id = self.tokenizer.sep_token_id
            pad_id = self.tokenizer.pad_token_id
            ids    = [cls_id] + head + [sep_id] + tail + [sep_id]
            pad_len = self.max_length - len(ids)
            ids    = ids + [pad_id] * pad_len
            mask   = [1] * (self.max_length - pad_len) + [0] * pad_len
            input_ids      = torch.tensor(ids,  dtype=torch.long)
            attention_mask = torch.tensor(mask, dtype=torch.long)

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "label":          torch.tensor(label, dtype=torch.long),
        }

def load_model(saved_dir, device):
    with open(os.path.join(saved_dir, "meta.json")) as f:
        meta = json.load(f)

    tokenizer = BertTokenizer.from_pretrained(saved_dir)
    model     = BinaryClassifier(meta["model_name"], meta["dropout"])
    model.load_state_dict(
        torch.load(os.path.join(saved_dir, "weights.pt"), map_location=device)
    )
    model.eval().to(device)

    temp_scaler = TemperatureScaler()
    temp_scaler.temperature = nn.Parameter(torch.tensor([meta["temp_weight"]]))
    temp_scaler = temp_scaler.to(device)

    return model, tokenizer, temp_scaler, meta

def load_jsonl_human(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append({"text": obj["text"], "label": 0,
                             "doc_id": str(obj["doc_id"])})
    return pd.DataFrame(records)


def load_jsonl_ai(path):
    source = os.path.splitext(os.path.basename(path))[0]
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append({"text": obj["text"], "label": 1,
                             "doc_id": f"{source}_{idx}"})
    return pd.DataFrame(records)

def get_probabilities(model, loader, temp_scaler):
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"]

            logits = model(input_ids, attention_mask).float()
            logits = temp_scaler(logits)
            probs  = torch.sigmoid(logits).cpu().numpy()

            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    return np.array(all_probs), np.array(all_labels)

def plot_roc(labels, probs, out_dir):
    fpr, tpr, _ = roc_curve(labels, probs)
    auroc       = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="steelblue", lw=2,
            label=f"ROC curve (AUROC = {auroc:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Human vs AI")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "roc_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"ROC curve saved       -> {path}")
    return auroc


def plot_pr(labels, probs, out_dir):
    precision, recall, _ = precision_recall_curve(labels, probs)
    auprc = auc(recall, precision)
    baseline = labels.mean()

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="tomato", lw=2,
            label=f"PR curve (AUPRC = {auprc:.4f})")
    ax.axhline(y=baseline, color="grey", linestyle="--", lw=1,
               label=f"Random baseline ({baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Human vs AI")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "pr_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"PR curve saved        -> {path}")
    return auprc


def plot_confusion(labels, preds, out_dir):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Human", "AI"],
                yticklabels=["Human", "AI"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved -> {path}")

def main(args):
    out_dir = args.out_dir or args.model_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nLoading model from {args.model_dir} ...")
    model, tokenizer, temp_scaler, meta = load_model(args.model_dir, device)
    threshold   = meta["threshold"]
    head_tokens = meta["head_tokens"]
    max_length  = meta["max_length"]
    print(f"  Threshold:    {threshold}")
    print(f"  Temp weight:  {meta['temp_weight']:.4f}")
    print(f"  Head tokens:  {head_tokens}  |  Tail tokens: {meta['tail_tokens']}")

    print("\nLoading test split...")
    df_all = pd.read_csv(args.test_file, dtype={"doc_id": str})
    df_all["text"] = df_all["text"].fillna("")
    print(f"  Total: {len(df_all)} | "
        f"Human: {(df_all['label']==0).sum()} | "
        f"AI: {(df_all['label']==1).sum()} | "
        f"Docs: {df_all['doc_id'].nunique()}")

    dataset = TextDataset(
        df_all["text"].tolist(), df_all["label"].tolist(),
        tokenizer, max_length, head_tokens,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=4,
    )

    print("\nRunning inference ...")
    probs, labels = get_probabilities(model, loader, temp_scaler)
    preds         = (probs > threshold).astype(int)

    auroc = roc_auc_score(labels, probs)
    auprc = average_precision_score(labels, probs)
    f1    = f1_score(labels, preds)
    acc   = accuracy_score(labels, preds)
    prec  = precision_score(labels, preds)
    rec   = recall_score(labels, preds)

    print("\n" + "=" * 52)
    print("  EVALUATION RESULTS")
    print("=" * 52)
    print(f"  AUROC:      {auroc:.4f}")
    print(f"  AUPRC:      {auprc:.4f}")
    print(f"  F1 score:   {f1:.4f}")
    print(f"  Accuracy:   {acc:.4f}")
    print(f"  Precision:  {prec:.4f}")
    print(f"  Recall:     {rec:.4f}")
    print(f"  Threshold:  {threshold:.4f}")
    print("=" * 52)
    print()
    print(classification_report(labels, preds, target_names=["Human", "AI"]))

    print("Saving plots ...")
    plot_roc(labels, probs, out_dir)
    plot_pr(labels, probs, out_dir)
    plot_confusion(labels, preds, out_dir)

    metrics = {
        "auroc":     round(float(auroc), 6),
        "auprc":     round(float(auprc), 6),
        "f1":        round(float(f1),    6),
        "accuracy":  round(float(acc),   6),
        "precision": round(float(prec),  6),
        "recall":    round(float(rec),   6),
        "threshold": float(threshold),
        "n_samples": int(len(labels)),
        "n_human":   int((labels == 0).sum()),
        "n_ai":      int((labels == 1).sum()),
    }
    metrics_path = os.path.join(out_dir, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved         -> {metrics_path}")
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate binary Human/AI classifier — AUROC, AUPRC, plots"
    )
    parser.add_argument(
        "--model_dir", required=True,
        help="Path to saved_model directory (contains weights.pt, meta.json, tokenizer)"
    )
    parser.add_argument(
        "--human_file",
        help="Path to human_corpus_ids.jsonl"
    )
    parser.add_argument(
        "--ai_dir",
        help="Directory containing AI JSONL files"
    )
    parser.add_argument(
        "--test_file", required=True,
        help="CSV saved by the training script (features_binary_final_with_text.csv)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Batch size for inference (default: 64)"
    )
    parser.add_argument(
        "--out_dir", default=None,
        help="Where to save plots and metrics (default: same as model_dir)"
    )
    args = parser.parse_args()
    main(args)