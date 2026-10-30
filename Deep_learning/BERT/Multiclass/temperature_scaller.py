import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits):
        return logits / self.temperature.clamp(min=1e-3)


def fit_temperature(model, val_loader):
    model.eval()
    temp_scaler = TemperatureScaler().to(device)
    criterion   = nn.BCEWithLogitsLoss()

    logits_list = []
    labels_list = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].float().to(device)
            logits         = model(input_ids, attention_mask)
            logits_list.append(logits.float().cpu())
            labels_list.append(labels.float().cpu())

    all_logits = torch.cat(logits_list).detach()
    all_labels = torch.cat(labels_list).detach()

    if not torch.isfinite(all_logits).all():
        print("  Temperature fitting: non-finite logits detected — using T=1.0")
        return temp_scaler

    logit_mean = all_logits.abs().mean().item()
    logit_std  = all_logits.std().item()
    print(f"  Logit stats — mean abs: {logit_mean:.2f}, std: {logit_std:.2f}")

    if logit_mean > 8.0:
        print(f"  Logits are very large ({logit_mean:.2f}) — skipping temperature fitting, using T=1.0")
        return temp_scaler

    try:
        all_logits = all_logits.to(device)
        all_labels = all_labels.to(device)

        optimizer = torch.optim.LBFGS(
            [temp_scaler.temperature], lr=0.01, max_iter=50
        )

        def eval_step():
            optimizer.zero_grad()
            scaled = all_logits / temp_scaler.temperature.clamp(min=1e-3)
            loss   = criterion(scaled, all_labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)

        learned_temp = temp_scaler.temperature.item()
        print(f"  Learned temperature: {learned_temp:.4f}")

        if not (0.01 <= learned_temp <= 10.0) or not torch.isfinite(temp_scaler.temperature).all():
            print(f"  Warning: temperature {learned_temp:.4f} out of safe range — resetting to 1.0")
            temp_scaler.temperature.data.fill_(1.0)

    except Exception as e:
        print(f"  Temperature fitting failed ({e}) — using T=1.0")
        temp_scaler.temperature.data.fill_(1.0)

    return temp_scaler


def fit_temperature_multiclass(model, val_loader):
    model.eval()
    temp_scaler = TemperatureScaler().to(device)
    criterion   = nn.CrossEntropyLoss()

    logits_list = []
    labels_list = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)
            logits         = model(input_ids, attention_mask)
            logits_list.append(logits.float().cpu())
            labels_list.append(labels.cpu())

    all_logits = torch.cat(logits_list).detach()
    all_labels = torch.cat(labels_list).detach()

    if not torch.isfinite(all_logits).all():
        print("  Temperature fitting: non-finite logits detected — using T=1.0")
        return temp_scaler

    logit_mean = all_logits.abs().mean().item()
    logit_std  = all_logits.std().item()
    print(f"  Logit stats — mean abs: {logit_mean:.2f}, std: {logit_std:.2f}")

    if logit_mean > 8.0:
        print(f"  Logits are very large ({logit_mean:.2f}) — skipping temperature fitting, using T=1.0")
        return temp_scaler

    try:
        all_logits = all_logits.to(device)
        all_labels = all_labels.to(device)

        optimizer = torch.optim.LBFGS(
            [temp_scaler.temperature], lr=0.01, max_iter=50
        )

        def eval_step():
            optimizer.zero_grad()
            scaled = all_logits / temp_scaler.temperature.clamp(min=1e-3)
            loss   = criterion(scaled, all_labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)

        learned_temp = temp_scaler.temperature.item()
        print(f"  Learned temperature: {learned_temp:.4f}")

        if not (0.01 <= learned_temp <= 10.0) or not torch.isfinite(temp_scaler.temperature).all():
            print(f"  Warning: temperature {learned_temp:.4f} out of safe range — resetting to 1.0")
            temp_scaler.temperature.data.fill_(1.0)

    except Exception as e:
        print(f"  Temperature fitting failed ({e}) — using T=1.0")
        temp_scaler.temperature.data.fill_(1.0)

    return temp_scaler