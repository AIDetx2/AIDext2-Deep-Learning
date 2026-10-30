# Deep Learning

This directory contains the scripts and resources required to train, evaluate, and analyse the BERT-based models developed for the AIDetx2 project. It covers the binary human-versus-AI text detection task and the multiclass task of attributing AI-generated text to its originating language model.

## Architecture

Both tasks use `bert-base-uncased` as the underlying language model, fine-tuned for sequence classification. The architecture consists of the following stages:


[BERT Architecture](media/bert_arch.png)

## BERT

### Binary

The binary BERT model is trained to distinguish between human-written and AI-generated text.

The pretrained `bert-base-uncased` model is fine-tuned using the binary training dataset. Each input is tokenized and passed through the BERT encoder, and the resulting `[CLS]` representation is used by a classification head to predict one of two classes: `Human` or `AI`.

The model is trained using the following configuration:

| Parameter | Value |
|---|---|
| Base model | `bert-base-uncased` |
| Optimizer | AdamW |
| Learning rate | `2e-5` |
| Weight decay | `0.01` |
| Dropout | `0.3` |
| Warmup ratio | `10%` |
| Maximum epochs | `10` |
| Early stopping patience | `3` |
| Loss function | Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`) |
| Selection metric | Validation F1-score |

The training process uses early stopping based on the validation F1-score to limit overfitting. The best-performing checkpoint according to this metric is retained for evaluation.

### Multiclass

The multiclass BERT model is trained to identify which of the five supported language models generated a given text. It uses the same pretrained `bert-base-uncased` backbone, but its classification head produces five output logits, corresponding to:

- `GPT-OSS`
- `DeepSeek`
- `Llama`
- `Mistral-7B`
- `Mistral-Nemo`

The training procedure follows the same fine-tuning strategy as the binary model, using AdamW, a learning rate of `2e-5`, weight decay of `0.01`, dropout of `0.3`, a warmup ratio of `10%`, and a maximum of 10 epochs. Early stopping is applied with a patience of 3 epochs.

Unlike the binary task, the multiclass model uses Cross-Entropy Loss (`CrossEntropyLoss`) and selects the best checkpoint based on the validation Macro F1-score. Macro F1 is used to give equal importance to each language model class, independently of its number of samples.

## Metrics

### Blocks

Evaluates the effect of different text block sizes on model performance. The experiments consider multiple block sizes and assess how the amount of text provided to the model affects its classification results for both the binary and multiclass tasks.

### Models Metrics

Evaluates the trained BERT models on the test set using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- AUROC
- AUPRC

For the binary task, the standard F1-score is reported. For the multiclass task, Macro F1-score is used as the primary metric, alongside the other evaluation metrics. Plots were also generated whenever relevant.

### Seeds

Evaluates the stability of the models across different random seeds. The experiments use the following seeds:

`[42, 123, 2024]`

The results are reported as the mean and standard deviation across the different runs, allowing the variability of model performance to be assessed.