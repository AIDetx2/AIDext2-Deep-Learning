"""
evaluate_multiclass.py
──────────────────────
Loads a saved multiclass classifier (AI source attribution) and computes:
  - Macro F1, Weighted F1, Accuracy, Precision, Recall
  - AUROC (macro one-vs-rest)
  - AUPRC (macro one-vs-rest)
  - Per-class breakdown of all metrics
  - Confusion matrix plot
  - Per-class F1 bar chart
  - ROC curves (one per class + macro average)
  - Precision-Recall curves (one per class + macro average)

Usage:
    python evaluate_multiclass.py \
        --model_dir  bert_models_multiclass/saved_model \
        --ai_dir     ../../Dataset/AI_final \
        --out_dir    bert_models_multiclass/evaluation
"""

import os
import sys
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
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from temperature_scaller import TemperatureScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*Token indices sequence length.*")
logging.getLogger("transformers").setLevel(logging.ERROR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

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
            enc = self.tokenizer(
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

def load_jsonl_ai(path, label):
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

def get_probs_and_labels(model, loader, temp_scaler):
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"]

            logits = model(input_ids, attention_mask).float()
            logits = logits / temp_scaler.temperature.clamp(min=1e-3)
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()

            all_probs.append(probs)
            all_labels.extend(labels.numpy())

    all_probs  = np.vstack(all_probs)        
    all_labels = np.array(all_labels)          
    all_preds  = np.argmax(all_probs, axis=1)

    return all_probs, all_labels, all_preds

COLORS = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"
]


def plot_confusion(labels, preds, class_names, out_dir):
    cm   = confusion_matrix(labels, preds)
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks); ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticks(ticks); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Normalised Confusion Matrix")

    thresh = 0.5
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{norm[i,j]:.2f}\n({cm[i,j]})",
                    ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > thresh else "black")

    fig.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved  -> {path}")


def plot_per_class_f1(labels, preds, class_names, out_dir):
    report    = classification_report(
        labels, preds, target_names=class_names, output_dict=True
    )
    f1_scores = [report[c]["f1-score"] for c in class_names]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(class_names, f1_scores, color=COLORS[:len(class_names)],
                  edgecolor="white")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-class F1 score (test set)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    for bar, score in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{score:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, "per_class_f1.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Per-class F1 chart saved -> {path}")


def plot_roc(labels, probs, class_names, out_dir):
    """One ROC curve per class (one-vs-rest) plus macro average."""
    n_classes   = len(class_names)
    labels_bin  = label_binarize(labels, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(7, 6))

    aucs = []
    for i, (name, color) in enumerate(zip(class_names, COLORS)):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        a = auc(fpr, tpr)
        aucs.append(a)
        ax.plot(fpr, tpr, color=color, lw=1.5,
                label=f"{name} (AUC = {a:.4f})")

    all_fpr = np.unique(np.concatenate(
        [roc_curve(labels_bin[:, i], probs[:, i])[0] for i in range(n_classes)]
    ))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= n_classes
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, color="black", lw=2, linestyle="--",
            label=f"Macro avg (AUC = {macro_auc:.4f})")

    ax.plot([0, 1], [0, 1], color="grey", linestyle=":", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — AI Source Attribution (one-vs-rest)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "roc_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"ROC curves saved        -> {path}")
    return macro_auc, aucs


def plot_pr(labels, probs, class_names, out_dir):
    n_classes  = len(class_names)
    labels_bin = label_binarize(labels, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(7, 6))

    auprc_list = []
    for i, (name, color) in enumerate(zip(class_names, COLORS)):
        prec, rec, _ = precision_recall_curve(labels_bin[:, i], probs[:, i])
        a = auc(rec, prec)
        auprc_list.append(a)
        ax.plot(rec, prec, color=color, lw=1.5,
                label=f"{name} (AUPRC = {a:.4f})")

    all_rec   = np.linspace(0, 1, 200)
    mean_prec = np.zeros_like(all_rec)
    for i in range(n_classes):
        prec, rec, _ = precision_recall_curve(labels_bin[:, i], probs[:, i])
        mean_prec += np.interp(all_rec, rec[::-1], prec[::-1])
    mean_prec /= n_classes
    macro_auprc = auc(all_rec, mean_prec)
    ax.plot(all_rec, mean_prec, color="black", lw=2, linestyle="--",
            label=f"Macro avg (AUPRC = {macro_auprc:.4f})")

    baseline = 1.0 / n_classes
    ax.axhline(y=baseline, color="grey", linestyle=":", lw=1,
               label=f"Random ({baseline:.2f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — AI Source Attribution (one-vs-rest)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "pr_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"PR curves saved         -> {path}")
    return macro_auprc, auprc_list
def main(args):
    out_dir = args.out_dir or args.model_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nLoading model from {args.model_dir} ...")
    model, tokenizer, temp_scaler, meta = load_model(args.model_dir, device)
    class_names = meta["class_names"]
    num_classes = meta["num_classes"]
    head_tokens = meta["head_tokens"]
    max_length  = meta["max_length"]

    print(f"  Classes ({num_classes}): {class_names}")
    print(f"  Temp weight: {meta['temp_weight']:.4f}")
    print(f"  Head: {head_tokens}  |  Tail: {meta['tail_tokens']}")

    print("\nLoading test split...")
    df_all = pd.read_csv(args.test_file, dtype={"doc_id": str})
    df_all["text"] = df_all["text"].fillna("")
    print(f"  Total: {len(df_all)} | Docs: {df_all['doc_id'].nunique()}")
    for i, name in enumerate(class_names):
        print(f"  {name}: {(df_all['label'] == i).sum()}")

    dataset = TextDataset(
        df_all["text"].tolist(), df_all["label"].tolist(),
        tokenizer, max_length, head_tokens,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=4,
    )

    print("\nRunning inference ...")
    probs, labels, preds = get_probs_and_labels(model, loader, temp_scaler)

    acc        = accuracy_score(labels, preds)
    f1_macro   = f1_score(labels, preds, average="macro")
    f1_weighted= f1_score(labels, preds, average="weighted")
    prec_macro = precision_score(labels, preds, average="macro")
    rec_macro  = recall_score(labels, preds, average="macro")

    labels_bin  = label_binarize(labels, classes=list(range(num_classes)))
    auroc_macro = roc_auc_score(labels_bin, probs, average="macro",
                                multi_class="ovr")
    auprc_macro = average_precision_score(labels_bin, probs, average="macro")

    print("\n" + "=" * 56)
    print("  EVALUATION RESULTS")
    print("=" * 56)
    print(f"  Accuracy:          {acc:.4f}")
    print(f"  Macro F1:          {f1_macro:.4f}")
    print(f"  Weighted F1:       {f1_weighted:.4f}")
    print(f"  Macro Precision:   {prec_macro:.4f}")
    print(f"  Macro Recall:      {rec_macro:.4f}")
    print(f"  Macro AUROC:       {auroc_macro:.4f}  (one-vs-rest)")
    print(f"  Macro AUPRC:       {auprc_macro:.4f}  (one-vs-rest)")
    print("=" * 56)
    print()
    print(classification_report(labels, preds, target_names=class_names))

    print("Saving plots ...")
    plot_confusion(labels, preds, class_names, out_dir)
    plot_per_class_f1(labels, preds, class_names, out_dir)
    macro_auroc_plot, per_class_auroc = plot_roc(labels, probs, class_names, out_dir)
    macro_auprc_plot, per_class_auprc = plot_pr(labels, probs, class_names, out_dir)

    metrics = {
        "accuracy":      round(float(acc),         6),
        "f1_macro":      round(float(f1_macro),     6),
        "f1_weighted":   round(float(f1_weighted),  6),
        "precision_macro": round(float(prec_macro), 6),
        "recall_macro":  round(float(rec_macro),    6),
        "auroc_macro":   round(float(auroc_macro),  6),
        "auprc_macro":   round(float(auprc_macro),  6),
        "per_class_auroc": {
            class_names[i]: round(float(v), 6)
            for i, v in enumerate(per_class_auroc)
        },
        "per_class_auprc": {
            class_names[i]: round(float(v), 6)
            for i, v in enumerate(per_class_auprc)
        },
        "n_samples":  int(len(labels)),
        "class_dist": {
            class_names[i]: int((labels == i).sum())
            for i in range(num_classes)
        },
    }
    metrics_path = os.path.join(out_dir, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved           -> {metrics_path}")
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate multiclass AI source attribution model"
    )
    parser.add_argument(
        "--model_dir", required=True,
        help="Path to saved_model directory (weights.pt, meta.json, tokenizer)"
    )
    parser.add_argument(
            "--test_file", required=True,
            help="CSV saved by the training script (features_multiclass_final_with_text.csv)")
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Inference batch size (default: 64)"
    )
    parser.add_argument(
        "--out_dir", default=None,
        help="Where to save plots and metrics (default: same as model_dir)"
    )
    args = parser.parse_args()
    main(args)