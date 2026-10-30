import os
import json
import time
import hashlib
import warnings
from functools import partial
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertModel, logging as hf_logging
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*Token indices sequence length.*")

SAVED_MODEL_DIR = "../multiclass/bert_models_multiclass/saved_model"
BLOCK_DIR = "Blocks_final_binary_text"
BLOCK_SIZES = [50, 100, 200, 500, 1000]
FULL_TEXT_SIZE = 1000
OUTPUT_DIR = "block_eval_dl_multiclass_output"

GENERATOR_NAMES = ["deepseek", "gpt_oss", "llama", "mistral7b", "mistral_nemo"]
LABEL_NAMES = {i: name for i, name in enumerate(GENERATOR_NAMES)}

SUBSAMPLED_SIZES = {50, 100, 200}   
SUBSAMPLE_FRACTION = 0.15
SUBSAMPLE_SEED = 42


def fraction_for_size(size):
    return SUBSAMPLE_FRACTION if size in SUBSAMPLED_SIZES else 1.0


DYNAMIC_PADDING = True
USE_AMP = False
RESUME = True
SAVE_PROBS = True
LOG_EVERY_BATCHES = 200
NUM_WORKERS = min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))

os.makedirs(OUTPUT_DIR, exist_ok=True)

def block_files(size):
    subdir = "mc_blocks_full" if size == FULL_TEXT_SIZE else f"mc_blocks_{size}"
    return {name: os.path.join(BLOCK_DIR, subdir, f"{name}.jsonl") for name in GENERATOR_NAMES}


def keep_doc(doc_id, fraction, seed):
    if fraction >= 1.0:
        return True
    h = int(hashlib.md5(f"{seed}:{doc_id}".encode("utf-8")).hexdigest()[:12], 16)
    return (h % 1_000_000) < fraction * 1_000_000


def load_jsonl(path, label, fraction=1.0, seed=42):
    records = []
    if not os.path.exists(path):
        print(f"[WARNING] {path} not found")
        return pd.DataFrame(columns=["text", "label", "doc_id"])
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            doc_id = str(obj["doc_id"])
            if not keep_doc(doc_id, fraction, seed):
                continue
            records.append({"text": obj["text"], "label": label, "doc_id": doc_id})
    return pd.DataFrame(records, columns=["text", "label", "doc_id"])


def assemble_ids(token_ids, cls_id, sep_id, head_tokens, tail_tokens):
    if len(token_ids) <= head_tokens + tail_tokens:
        return [cls_id] + token_ids + [sep_id]
    return ([cls_id] + token_ids[:head_tokens] + [sep_id]
            + token_ids[-tail_tokens:] + [sep_id])


def compute_multiclass_metrics(df_test, y_pred):
    y_test = df_test["label"].values.astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    all_labels = sorted(LABEL_NAMES.keys())
    target_names = [LABEL_NAMES[i] for i in all_labels]

    block_f1 = f1_score(y_test, y_pred, labels=all_labels, average="macro", zero_division=0)
    block_acc = accuracy_score(y_test, y_pred)
    report_block = classification_report(
        y_test, y_pred, labels=all_labels, target_names=target_names,
        output_dict=True, zero_division=0,
    )
    print(f"Block-level - Macro F1: {block_f1:.4f} | Acc: {block_acc:.4f}")
    print(classification_report(y_test, y_pred, labels=all_labels, target_names=target_names, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred, labels=all_labels))

    per_class_block = {f"block_f1_{name}": report_block[name]["f1-score"] for name in target_names}

    tmp = df_test[["doc_id", "label"]].copy()
    tmp["pred"] = y_pred
    y_true_doc, y_pred_doc = [], []
    for _, group in tmp.groupby("doc_id"):
        y_true_doc.append(int(group["label"].iloc[0]))
        y_pred_doc.append(int(Counter(group["pred"]).most_common(1)[0][0]))
    y_true_doc = np.asarray(y_true_doc)
    y_pred_doc = np.asarray(y_pred_doc)

    doc_f1 = f1_score(y_true_doc, y_pred_doc, labels=all_labels, average="macro", zero_division=0)
    doc_acc = accuracy_score(y_true_doc, y_pred_doc)
    report_doc = classification_report(
        y_true_doc, y_pred_doc, labels=all_labels, target_names=target_names,
        output_dict=True, zero_division=0,
    )
    print(f"Document-level - Macro F1: {doc_f1:.4f} | Acc: {doc_acc:.4f}")
    print(classification_report(y_true_doc, y_pred_doc, labels=all_labels, target_names=target_names, zero_division=0))

    per_class_doc = {f"doc_f1_{name}": report_doc[name]["f1-score"] for name in target_names}

    errors = int(np.sum(y_test != y_pred))
    result = {
        "n_docs": int(df_test["doc_id"].nunique()), "n_blocks": int(len(df_test)),
        "block_f1": block_f1, "block_acc": block_acc,
        "doc_f1": doc_f1, "doc_acc": doc_acc,
        "error_rate": errors / len(y_test),
    }
    result.update(per_class_block)
    result.update(per_class_doc)
    return result

class MulticlassClassifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(768, 256)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        x = self.dropout(cls)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout2(x)
        return self.fc2(x)


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits):
        return logits / self.temperature.clamp(min=1e-3)


class PaddedTextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512, head_tokens=256):
        self.tail_tokens = max_length - 3 - head_tokens
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.head_tokens = head_tokens

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            token_ids = self.tokenizer.encode(text, add_special_tokens=False, truncation=False)

        if len(token_ids) <= self.head_tokens + self.tail_tokens:
            enc = self.tokenizer(
                text, max_length=self.max_length, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            input_ids = enc["input_ids"].squeeze()
            attention_mask = enc["attention_mask"].squeeze()
        else:
            ids = assemble_ids(token_ids, self.tokenizer.cls_token_id,
                               self.tokenizer.sep_token_id,
                               self.head_tokens, self.tail_tokens)
            pad_len = self.max_length - len(ids)
            mask = [1] * len(ids) + [0] * pad_len
            ids = ids + [self.tokenizer.pad_token_id] * pad_len
            input_ids = torch.tensor(ids, dtype=torch.long)
            attention_mask = torch.tensor(mask, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class DynamicTextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512, head_tokens=256):
        self.tail_tokens = max_length - 3 - head_tokens
        self.texts = texts
        self.tokenizer = tokenizer
        self.head_tokens = head_tokens

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            token_ids = self.tokenizer.encode(self.texts[idx], add_special_tokens=False, truncation=False)
        return assemble_ids(token_ids, self.tokenizer.cls_token_id,
                            self.tokenizer.sep_token_id,
                            self.head_tokens, self.tail_tokens)


def collate_dynamic(batch_ids, pad_id):
    max_len = max(len(x) for x in batch_ids)
    input_ids = torch.full((len(batch_ids), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch_ids), max_len), dtype=torch.long)
    for i, ids in enumerate(batch_ids):
        input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def load_model(saved_dir, device):
    with open(os.path.join(saved_dir, "meta.json")) as f:
        meta = json.load(f)
    tokenizer = BertTokenizer.from_pretrained(saved_dir)
    model = MulticlassClassifier(meta["model_name"], meta["num_classes"], meta["dropout"])
    model.load_state_dict(torch.load(os.path.join(saved_dir, "weights.pt"), map_location=device))
    model.eval().to(device)
    temp_scaler = TemperatureScaler()
    temp_scaler.temperature = nn.Parameter(torch.tensor([meta["temp_weight"]]))
    temp_scaler = temp_scaler.to(device)
    return model, tokenizer, temp_scaler, meta


@torch.no_grad()
def predict_probs(model, tokenizer, temp_scaler, meta, texts, device, batch_size):
    if DYNAMIC_PADDING:
        ds = DynamicTextDataset(texts, tokenizer, meta["max_length"], meta["head_tokens"])
        collate = partial(collate_dynamic, pad_id=tokenizer.pad_token_id)
    else:
        ds = PaddedTextDataset(texts, tokenizer, meta["max_length"], meta["head_tokens"])
        collate = None
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS,
                        collate_fn=collate, pin_memory=(device.type == "cuda"))
    use_amp = USE_AMP and device.type == "cuda"

    all_probs = []
    n_batches = len(loader)
    t0 = time.perf_counter()
    for i, batch in enumerate(loader, 1):
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(ids, mask)
        else:
            logits = model(ids, mask)
        logits = logits.float() / temp_scaler.temperature.clamp(min=1e-3)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        if i % LOG_EVERY_BATCHES == 0 or i == n_batches:
            elapsed = time.perf_counter() - t0
            eta = (n_batches - i) / (i / elapsed)
            print(f"  batch {i}/{n_batches} ({elapsed/60:.1f} min elapsed, ETA {eta/60:.1f} min)", flush=True)
    return np.concatenate(all_probs, axis=0)


def evaluate_block_size(model, tokenizer, temp_scaler, meta, size, device, batch_size):
    frac = fraction_for_size(size)
    paths = block_files(size)
    df_parts = [
        load_jsonl(path, label=i, fraction=frac, seed=SUBSAMPLE_SEED)
        for i, (name, path) in enumerate(paths.items())
    ]
    df_test = pd.concat([p for p in df_parts if len(p) > 0], ignore_index=True)
    if len(df_test) == 0:
        return None

    tag = f"SUBSAMPLED fraction={frac}" if frac < 1.0 else "full test set"
    print(f"Blocks: {len(df_test):,} | documents: {df_test['doc_id'].nunique():,} ({tag})", flush=True)
    print(f"Label distribution: {Counter(df_test['label'])}")

    t0 = time.perf_counter()
    probs = predict_probs(model, tokenizer, temp_scaler, meta, df_test["text"].tolist(), device, batch_size)
    elapsed = time.perf_counter() - t0
    print(f"Inference done in {elapsed/60:.1f} min ({len(df_test)/elapsed:.1f} blocks/s)", flush=True)

    if SAVE_PROBS:
        np.savez_compressed(
            os.path.join(OUTPUT_DIR, f"probs_{size}.npz"),
            doc_id=df_test["doc_id"].values.astype(str),
            label=df_test["label"].values.astype(int),
            probs=probs,
        )

    y_pred = np.argmax(probs, axis=-1)
    result = compute_multiclass_metrics(df_test, y_pred)
    result["inference_seconds"] = elapsed
    result["subsample_fraction"] = frac
    return result


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 64 if device.type == "cuda" else 32
    if device.type == "cuda":
        print(f"Device: GPU ({torch.cuda.get_device_name(0)}) | AMP: {USE_AMP} | dynamic padding: {DYNAMIC_PADDING}")
    else:
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        print(f"Device: CPU ({torch.get_num_threads()} threads) | dynamic padding: {DYNAMIC_PADDING}")
    print(f"Subsampled sizes: {sorted(SUBSAMPLED_SIZES)} at fraction={SUBSAMPLE_FRACTION} "
          f"| all other sizes: full test set")

    print(f"Loading model from: {SAVED_MODEL_DIR}")
    model, tokenizer, temp_scaler, meta = load_model(SAVED_MODEL_DIR, device)

    results_path = os.path.join(OUTPUT_DIR, "block_size_results.csv")
    summary_results, done_sizes = [], set()
    if RESUME and os.path.exists(results_path):
        prev = pd.read_csv(results_path)
        if "subsample_fraction" in prev.columns:
            prev["_expected_fraction"] = prev["size"].apply(fraction_for_size)
            matches = np.isclose(prev["subsample_fraction"].astype(float), prev["_expected_fraction"])
            prev_valid = prev[matches].drop(columns=["_expected_fraction"])
            prev_stale = prev[~matches]
            if len(prev_stale) > 0:
                print(f"Sizes with a stale subsample fraction (will be redone): "
                      f"{sorted(prev_stale['size'].astype(int).tolist())}")
            summary_results = prev_valid.to_dict("records")
            done_sizes = set(int(s) for s in prev_valid["size"])
            if done_sizes:
                print(f"Resuming: sizes already done = {sorted(done_sizes)}")
        else:
            print("Existing results have no subsample_fraction column (older format) -> "
                  "starting fresh for all sizes.")

    for size in BLOCK_SIZES:
        if size in done_sizes:
            print(f"\n-- BLOCK SIZE {size}: already done, skipping --")
            continue
        print(f"\n== BLOCK SIZE: {'full' if size == FULL_TEXT_SIZE else size} ==", flush=True)
        result = evaluate_block_size(model, tokenizer, temp_scaler, meta, size, device, batch_size)
        if result is None:
            print(f"[SKIP] no data for block size {size}")
            continue
        result["size"] = size
        summary_results.append(result)
        pd.DataFrame(summary_results).to_csv(results_path, index=False)

    if not summary_results:
        raise SystemExit("No block-size files found -- check BLOCK_DIR.")

    df_results = pd.DataFrame(summary_results).sort_values("size")
    df_results.to_csv(results_path, index=False)
    print("\n== FINAL SUMMARY ==")
    print(df_results[["size", "n_docs", "n_blocks", "block_f1", "doc_f1",
                       "block_acc", "doc_acc"]].to_string(index=False))

    plt.figure()
    plt.plot(df_results["size"], df_results["block_f1"], marker='o', label="Block Macro F1")
    plt.plot(df_results["size"], df_results["doc_f1"], marker='o', linestyle='--', label="Doc Macro F1")
    plt.xlabel("Block Size (words)"); plt.ylabel("Macro F1 Score")
    plt.title("Macro F1 vs Block Size (BERT multiclass)")
    plt.legend(); plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "macro_f1_vs_block_size.png"), dpi=150); plt.close()

    plt.figure()
    plt.plot(df_results["size"], df_results["block_acc"], marker='o', label="Block Acc")
    plt.plot(df_results["size"], df_results["doc_acc"], marker='o', linestyle='--', label="Doc Acc")
    plt.xlabel("Block Size (words)"); plt.ylabel("Accuracy")
    plt.title("Accuracy vs Block Size (BERT multiclass)")
    plt.legend(); plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_vs_block_size.png"), dpi=150); plt.close()

    plt.figure()
    plt.plot(df_results["size"], df_results["error_rate"], marker='o')
    plt.xlabel("Block Size (words)"); plt.ylabel("Error Rate")
    plt.title("Error Rate vs Block Size (BERT multiclass)")
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "error_rate.png"), dpi=150); plt.close()

    print(f"\nAll plots + block_size_results.csv (+ probs_*.npz) saved to: {OUTPUT_DIR}/")
    print("Per-class F1 breakdown (all 5 families, per block size) is in "
          "block_size_results.csv -- useful as an appendix table.")