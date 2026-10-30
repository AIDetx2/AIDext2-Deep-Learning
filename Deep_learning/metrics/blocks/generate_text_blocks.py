import os
import json
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

MODE = "multiclass"   # "binary" or "multiclass"
RANDOM_STATE = 42
BLOCK_SIZES = [50, 100, 200, 500]
OUTPUT_DIR = "Blocks_final_binary_text"

HUMAN_PATH = "../../Dataset/Human/human_corpus_ids.jsonl"
AI_FILES_BINARY = {
    "llama": "../../Dataset/AI_final/llama_ids.jsonl",
    "gpt_oss": "../../Dataset/AI_final/gpt_oss.jsonl",
    "deepseek": "../../Dataset/AI_final/deepseek_ids.jsonl",
    "mistral7b": "../../Dataset/AI_final/mistral_7b_ids.jsonl",
    "mistral_nemo": "../../Dataset/AI_final/mistral_nemo_ids_updated.jsonl",
}

AI_FILES_MULTICLASS = {
    "deepseek": ("../../Dataset/AI_final/deepseek_ids.jsonl", 0),
    "gpt_oss": ("../../Dataset/AI_final/gpt_oss.jsonl", 1),
    "llama": ("../../Dataset/AI_final/llama_ids.jsonl", 2),
    "mistral7b": ("../../Dataset/AI_final/mistral_7b_ids.jsonl", 3),
    "mistral_nemo": ("../../Dataset/AI_final/mistral_nemo_ids_updated.jsonl", 4),
}

def load_jsonl_human(path, label):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append({"text": obj["text"], "label": label, "doc_id": str(obj["doc_id"])})
    return pd.DataFrame(records)


def load_jsonl_ai(path, label, doc_id_prefix=None):
    source = doc_id_prefix or os.path.splitext(os.path.basename(path))[0]
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            doc_id = obj.get("doc_id", idx)
            records.append({"text": obj["text"], "label": label, "doc_id": f"{source}_{doc_id}"})
    return pd.DataFrame(records)

def reconstruct_test_split(df_all):
    groups = df_all["doc_id"].values

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE)
    train_idx, temp_idx = next(gss_outer.split(df_all, df_all["label"], groups))
    df_temp = df_all.iloc[temp_idx].reset_index(drop=True)

    groups_temp = df_temp["doc_id"].values
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=RANDOM_STATE)
    val_idx, test_idx = next(gss_inner.split(df_temp, df_temp["label"], groups_temp))

    df_test = df_temp.iloc[test_idx].reset_index(drop=True)
    return df_test


def chunk_text(text, block_size):
    words = text.split()
    chunks = []
    for i in range(0, len(words), block_size):
        chunk_words = words[i:i + block_size]
        if chunk_words:
            chunks.append(" ".join(chunk_words))
    return chunks

def write_jsonl(records, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def chunk_dataframe(df_test, block_size):
    records = []
    for _, row in df_test.iterrows():
        chunks = chunk_text(row["text"], block_size)
        for chunk in chunks:
            records.append({"text": chunk, "doc_id": row["doc_id"]})
    return records

if __name__ == "__main__":
    if MODE == "binary":
        print("Loading binary raw-text data...")
        df_human = load_jsonl_human(HUMAN_PATH, label=0)
        print(f"Human: {len(df_human)} docs")

        df_test_human = reconstruct_test_split(df_human) if len(df_human) > 0 else df_human

        df_ai_parts = []
        for name, path in AI_FILES_BINARY.items():
            if not os.path.exists(path):
                print(f"[WARNING] {path} not found — skipping")
                continue
            df_part = load_jsonl_ai(path, label=1)
            df_ai_parts.append(df_part)
        df_ai = pd.concat(df_ai_parts, ignore_index=True)

        df_all = pd.concat([df_human, df_ai], ignore_index=True)
        df_test = reconstruct_test_split(df_all)

        df_test_human = df_test[df_test["label"] == 0]
        df_test_ai = df_test[df_test["label"] == 1]

        print(f"Test set: {len(df_test_human)} human blocks | {len(df_test_ai)} AI blocks "
              f"| {df_test['doc_id'].nunique()} unique documents")

        write_jsonl(
            df_test_human[["text", "doc_id"]].to_dict("records"),
            os.path.join(OUTPUT_DIR, "human_blocks_full.jsonl"),
        )
        write_jsonl(
            df_test_ai[["text", "doc_id"]].to_dict("records"),
            os.path.join(OUTPUT_DIR, "ai_blocks_full", "all_generators.jsonl"),
        )
        print(f"Saved full-text test files.")

        for size in BLOCK_SIZES:
            human_records = chunk_dataframe(df_test_human, size)
            write_jsonl(human_records, os.path.join(OUTPUT_DIR, f"human_blocks_{size}.jsonl"))

            ai_records = chunk_dataframe(df_test_ai, size)
            write_jsonl(ai_records, os.path.join(OUTPUT_DIR, f"ai_blocks_{size}", "all_generators.jsonl"))

            print(f"Block size {size}: {len(human_records)} human chunks | {len(ai_records)} AI chunks")

    elif MODE == "multiclass":
        print("Loading multiclass raw-text data...")
        df_parts = []
        for name, (path, label) in AI_FILES_MULTICLASS.items():
            if not os.path.exists(path):
                print(f"[WARNING] {path} not found — skipping")
                continue
            df_part = load_jsonl_ai(path, label, doc_id_prefix=name)
            df_parts.append(df_part)
        df_all = pd.concat(df_parts, ignore_index=True)

        df_test = reconstruct_test_split(df_all)
        print(f"Test set: {len(df_test)} blocks | {df_test['doc_id'].nunique()} unique documents")

        for name, (path, label) in AI_FILES_MULTICLASS.items():
            df_gen = df_test[df_test["label"] == label]
            write_jsonl(
                df_gen[["text", "doc_id"]].to_dict("records"),
                os.path.join(OUTPUT_DIR, "mc_blocks_full", f"{name}.jsonl"),
            )

        for size in BLOCK_SIZES:
            for name, (path, label) in AI_FILES_MULTICLASS.items():
                df_gen = df_test[df_test["label"] == label]
                records = chunk_dataframe(df_gen, size)
                write_jsonl(records, os.path.join(OUTPUT_DIR, f"mc_blocks_{size}", f"{name}.jsonl"))
            print(f"Block size {size} done for all generators.")

    else:
        raise ValueError(f"Unknown MODE: {MODE!r} (use 'binary' or 'multiclass')")

    print(f"\nDone. Block-size text files saved under: {OUTPUT_DIR}/")