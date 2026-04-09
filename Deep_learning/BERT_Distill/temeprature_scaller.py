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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits):
        return logits / self.temperature
    
    def fit_temperature(model, val_loader):
        model.eval()
        scaler = TemperatureScaler().to(device)

        logits_list = []
        labels_list = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["label"].float().to(device)

                logits = model(input_ids, attention_mask)

                logits_list.append(logits)
                labels_list.append(labels)

        logits = torch.cat(logits_list)
        labels = torch.cat(labels_list)

        optimizer = torch.optim.LBFGS([scaler.temperature], lr=0.01, max_iter=50)
        criterion = nn.BCEWithLogitsLoss()

        def eval():
            optimizer.zero_grad()
            loss = criterion(scaler(logits), labels)
            loss.backward()
            return loss

        optimizer.step(eval)

        print(f"Learned temperature: {scaler.temperature.item():.4f}")
        return scaler