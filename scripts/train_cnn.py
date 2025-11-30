"""
Train a lightweight CNN on OHLC data to power the VisualCNNEngine.

This script builds supervised samples from historical OHLCV data (rolling
windows) and trains a simple Conv1D classifier whose embedding head is exported
as a TorchScript module for live inference.

Example:
PYTHONPATH=. .venv/bin/python scripts/train_cnn.py \
    --csv data/raw/XAUUSD/1h.csv \
    --symbol XAUUSD \
    --lookback 128 \
    --forecast 8 \
    --epochs 3 \
    --output models/cnn_ohlc_live.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split


def load_ohlc(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        sep=r"\s+",
        header=None,
        names=["date", "time", "open", "high", "low", "close", "volume"],
    )
    df["timestamp"] = pd.to_datetime(df["date"] + " " + df["time"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    out = df[["timestamp", "open", "high", "low", "close"]].copy()
    for col in ["open", "high", "low", "close"]:
        out[col] = out[col].astype(float)
    return out


class OHLCDataset(Dataset):
    def __init__(self, df: pd.DataFrame, lookback: int, forecast: int, threshold: float):
        self.lookback = lookback
        self.forecast = forecast
        self.threshold = threshold
        self.arr = df[["open", "high", "low", "close"]].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return max(0, len(self.arr) - self.lookback - self.forecast)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        window = self.arr[idx : idx + self.lookback].copy()  # (lookback, 4)
        window = window.T  # (4, lookback)
        window = (window - window.mean(axis=1, keepdims=True)) / (window.std(axis=1, keepdims=True) + 1e-6)
        future_close = self.arr[idx + self.lookback + self.forecast - 1, 3]
        current_close = self.arr[idx + self.lookback - 1, 3]
        ret = (future_close - current_close) / max(current_close, 1e-6)
        label = 1 if ret >= self.threshold else 0
        return torch.from_numpy(window), torch.tensor(label, dtype=torch.long)


class SimpleOHLCCNN(nn.Module):
    def __init__(self, lookback: int, embedding_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, embedding_dim),
            nn.Tanh(),
        )
        self.classifier = nn.Linear(embedding_dim, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(x)
        emb = self.embedding(feat)
        logits = self.classifier(emb)
        return emb, logits


def train_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct = 0
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        _, logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(labels)
        total += len(labels)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
    return total_loss / max(total, 1), correct / max(total, 1)


def eval_epoch(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            _, logits = model(inputs)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * len(labels)
            total += len(labels)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
    return total_loss / max(total, 1), correct / max(total, 1)


def export_model(model: nn.Module, lookback: int, output_path: Path) -> None:
    model.eval()
    example = torch.zeros(1, 4, lookback)

    class EmbeddingWrapper(nn.Module):
        def __init__(self, backbone: nn.Module):
            super().__init__()
            self.backbone = backbone

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            emb, _ = self.backbone(x)
            return emb

    wrapper = EmbeddingWrapper(model)
    scripted = torch.jit.trace(wrapper, example)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OHLC CNN for VisualCNNEngine.")
    parser.add_argument("--csv", required=True, help="Path to whitespace-separated OHLC csv (e.g., data/raw/XAUUSD/1h.csv)")
    parser.add_argument("--lookback", type=int, default=128)
    parser.add_argument("--forecast", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.0, help="Return threshold for label=1 (e.g., 0.0005).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", default="models/cnn_ohlc_live.pt")
    parser.add_argument("--val-split", type=float, default=0.2)
    args = parser.parse_args()

    df = load_ohlc(Path(args.csv))
    dataset = OHLCDataset(df, args.lookback, args.forecast, args.threshold)
    val_len = int(len(dataset) * args.val_split)
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(dataset, [train_len, val_len])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleOHLCCNN(args.lookback).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = eval_epoch(model, val_loader, device)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.3f}"
        )

    output_path = Path(args.output)
    export_model(model.cpu(), args.lookback, output_path)
    print(f"Saved TorchScript model to {output_path}")


if __name__ == "__main__":
    main()
