#!/usr/bin/env python3
"""
AE / DAE / VAE benchmarking for anomaly detection on CICIDS2017 flow CSVs.

Assumptions:
- Input is one or more CICFlowMeter CSV files (MachineLearningCSV format).
- There is a label column (default: "Label") with benign label "BENIGN".
- We train on BENIGN only, validate/test on BENIGN + attacks.

Usage examples:
  python vae_cicids.py --csv "MachineLearningCSV/*.csv" --model ae
  python vae_cicids.py --csv "MachineLearningCSV/*.csv" --model dae
  python vae_cicids.py --csv "MachineLearningCSV/*.csv" --model vae
  
  (upload CICIDS2017 data to MachineLearningCSV folder before running)

Tips:
- Start with one day file first (e.g., Tuesday-WorkingHours...) then scale up.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------
# Reproducibility
# -----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Data utilities
# -----------------------------
def load_cicids_csvs(
    patterns: List[str],
    label_col: str = "Label",
) -> pd.DataFrame:
    paths: List[str] = []
    for p in patterns:
        paths.extend(glob.glob(p))
    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"No CSVs matched patterns: {patterns}")

    dfs = []
    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        # ✅ Strip column names early (CICIDS2017 often has leading spaces)
        df.columns = [c.strip() for c in df.columns]

        if label_col not in df.columns:
            raise ValueError(
                f"Label column '{label_col}' not found in {path}. "
                f"Columns: {list(df.columns)[:20]}..."
            )
        df["__source_file__"] = os.path.basename(path)
        dfs.append(df)

    out = pd.concat(dfs, axis=0, ignore_index=True)
    return out


def clean_and_vectorize(
    df: pd.DataFrame,
    label_col: str,
    drop_cols: Optional[List[str]] = None,
    max_rows: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Returns:
      X: float32 matrix
      y_attack: {0,1} array (1 = attack/anomaly)
      feature_names
    """
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=0).reset_index(drop=True)

    # Basic cleanup: replace inf with nan, strip spaces in column names
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Optional drop
    if drop_cols:
        for c in drop_cols:
            if c in df.columns:
                df.drop(columns=[c], inplace=True)

    # Separate labels
    y_raw = df[label_col].astype(str).fillna("")
    df.drop(columns=[label_col], inplace=True)

    # Drop obvious non-feature columns if present
    # (CICFlowMeter CSVs sometimes include strings like Timestamp)
    for c in ["Timestamp", "Flow ID", "Src IP", "Dst IP", "Source IP", "Destination IP"]:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    # Keep only numeric columns
    numeric_df = df.select_dtypes(include=[np.number]).copy()

    # Some CIC CSVs have spaces in column names like "Flow Bytes/s" etc. That's fine.

    # Replace inf, -inf -> nan, then drop rows with nan
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)
    valid_mask = ~numeric_df.isna().any(axis=1)
    numeric_df = numeric_df.loc[valid_mask].copy()
    y_raw = y_raw.loc[valid_mask].reset_index(drop=True)

    # Build binary anomaly label: 0 = benign, 1 = attack
    y_attack = (y_raw.str.upper() != "BENIGN").astype(np.int64).to_numpy()

    # X = numeric_df.to_numpy(dtype=np.float32, copy=True)
    numeric_df = np.log1p(numeric_df.clip(lower=0))

    X = numeric_df.to_numpy(dtype=np.float32, copy=True)
    feature_names = list(numeric_df.columns)
    return X, y_attack, feature_names


# -----------------------------
# Models
# -----------------------------
class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], latent_dim: int):
        super().__init__()
        dims = [in_dim] + hidden
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.net = nn.Sequential(*layers)
        self.to_latent = nn.Linear(dims[-1], latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        z = self.to_latent(h)
        return z


class MLPDecoder(nn.Module):
    def __init__(self, out_dim: int, hidden: List[int], latent_dim: int):
        super().__init__()
        dims = [latent_dim] + hidden
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.net = nn.Sequential(*layers)
        self.to_out = nn.Linear(dims[-1], out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.net(z)
        xhat = self.to_out(h)
        return xhat


class AE(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], latent_dim: int):
        super().__init__()
        self.enc = MLPEncoder(in_dim, hidden, latent_dim)
        self.dec = MLPDecoder(in_dim, hidden[::-1], latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(x)
        xhat = self.dec(z)
        return xhat


class VAE(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], latent_dim: int):
        super().__init__()
        dims = [in_dim] + hidden
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.enc_net = nn.Sequential(*layers)
        self.mu = nn.Linear(dims[-1], latent_dim)
        self.logvar = nn.Linear(dims[-1], latent_dim)
        self.dec = MLPDecoder(in_dim, hidden[::-1], latent_dim)

    def reparam(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc_net(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        z = self.reparam(mu, logvar)
        xhat = self.dec(z)
        return xhat, mu, logvar


# -----------------------------
# Training / scoring
# -----------------------------
@dataclass
class TrainConfig:
    batch_size: int = 4096
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-5
    hidden: Tuple[int, ...] = (256, 128)
    latent_dim: int = 32
    dae_noise_std: float = 0.1
    vae_beta: float = 1.0  # beta-VAE KL weight
    patience: int = 7
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def reconstruction_error(x: torch.Tensor, xhat: torch.Tensor) -> torch.Tensor:
    # Per-sample MSE across features
    return torch.mean((xhat - x) ** 2, dim=1)


def train_ae_like(
    model: nn.Module,
    train_loader: DataLoader,
    val_tensors: Tuple[torch.Tensor, torch.Tensor],  # (X_val, y_val_attack)
    cfg: TrainConfig,
    kind: str,  # "ae" | "dae" | "vae"
) -> Dict[str, float]:
    model = model.to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val = float("inf")
    best_state = None
    bad = 0

    X_val, y_val = val_tensors
    X_val = X_val.to(cfg.device)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []

        for (xb,) in train_loader:
            xb = xb.to(cfg.device)

            if kind == "dae":
                noisy = xb + cfg.dae_noise_std * torch.randn_like(xb)
                x_in = noisy
            else:
                x_in = xb

            opt.zero_grad(set_to_none=True)

            if kind == "vae":
                xhat, mu, logvar = model(x_in)  # type: ignore
                recon = F.mse_loss(xhat, xb, reduction="mean")
                # KL divergence to N(0,1)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon + cfg.vae_beta * kl
            else:
                xhat = model(x_in)
                loss = F.mse_loss(xhat, xb, reduction="mean")

            loss.backward()
            opt.step()
            losses.append(loss.item())

        # Validation: we only track mean recon error on benign val points
        model.eval()
        with torch.no_grad():
            if kind == "vae":
                xhat, _, _ = model(X_val)  # type: ignore
            else:
                xhat = model(X_val)
            err = reconstruction_error(X_val, xhat).detach().cpu().numpy()
            yv = y_val.cpu().numpy()
            benign_err = err[yv == 0]
            val_metric = float(np.mean(benign_err)) if benign_err.size else float(np.mean(err))

        if val_metric < best_val - 1e-8:
            best_val = val_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if bad >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {"best_val_mean_benign_recon": best_val}


def score_model(
    model: nn.Module,
    X: torch.Tensor,
    cfg: TrainConfig,
    kind: str,
    batch_size: int = 8192,
) -> np.ndarray:
    model.eval()
    model.to(cfg.device)
    errs = []
    dl = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=False, drop_last=False)
    with torch.no_grad():
        for (xb,) in dl:
            xb = xb.to(cfg.device)
            if kind == "vae":
                xhat, _, _ = model(xb)  # type: ignore
            else:
                xhat = model(xb)
            e = reconstruction_error(xb, xhat).detach().cpu().numpy()
            errs.append(e)
    return np.concatenate(errs, axis=0)


def choose_threshold_max_f1(scores: np.ndarray, y_attack: np.ndarray) -> Tuple[float, float]:
    """
    Choose threshold that maximizes F1 on the provided set.
    Returns (best_threshold, best_f1).
    """
    # precision_recall_curve expects positive label = 1
    p, r, th = precision_recall_curve(y_attack, scores)
    # th has length = len(p)-1. We'll align by taking f1 for thresholds.
    f1s = 2 * (p[:-1] * r[:-1]) / (p[:-1] + r[:-1] + 1e-12)
    best_idx = int(np.nanargmax(f1s)) if len(f1s) else 0
    best_th = float(th[best_idx]) if len(th) else float(np.median(scores))
    best_f1 = float(f1s[best_idx]) if len(f1s) else 0.0
    return best_th, best_f1


def metrics_from_scores(scores: np.ndarray, y_attack: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (scores >= threshold).astype(np.int64)
    out: Dict[str, float] = {}
    # AUCs can fail if only one class present
    try:
        out["roc_auc"] = float(roc_auc_score(y_attack, scores))
    except Exception:
        out["roc_auc"] = float("nan")
    try:
        out["pr_auc"] = float(average_precision_score(y_attack, scores))
    except Exception:
        out["pr_auc"] = float("nan")
    out["f1"] = float(f1_score(y_attack, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_attack, y_pred, labels=[0, 1]).ravel()
    out.update({"tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp)})
    out["tpr"] = float(tp / (tp + fn + 1e-12))
    out["fpr"] = float(fp / (fp + tn + 1e-12))
    return out


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="CSV glob(s) or file(s), e.g. MachineLearningCSV/*.csv")
    ap.add_argument("--label-col", default="Label", help="Label column name (default: Label)")
    ap.add_argument("--benign-label", default="BENIGN", help="Benign label string (default: BENIGN)")
    ap.add_argument("--model", choices=["ae", "dae", "vae", "all"], default="all")
    ap.add_argument("--max-rows", type=int, default=None, help="Optional row cap for quick tests")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--val-size", type=float, default=0.2, help="Validation fraction from remaining after test split")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--hidden", type=str, default="256,128", help="Hidden layer sizes, comma-separated")
    ap.add_argument("--latent-dim", type=int, default=32)
    ap.add_argument("--dae-noise-std", type=float, default=0.1)
    ap.add_argument("--vae-beta", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    set_seed(args.seed)

    df = load_cicids_csvs(args.csv, label_col=args.label_col)

    # Normalize label handling: ensure benign label match is case-insensitive
    df[args.label_col] = df[args.label_col].astype(str)
    is_benign = df[args.label_col].str.upper() == args.benign_label.upper()

    X_all, y_attack_all, feat_names = clean_and_vectorize(
        df,
        label_col=args.label_col,
        drop_cols=["__source_file__"],  # keep out of features
        max_rows=args.max_rows,
    )

    # Recompute benign mask after row drops in clean_and_vectorize:
    # y_attack_all already matches cleaned rows; benign is y_attack==0.
    is_benign_clean = (y_attack_all == 0)

    # Split: stratified on y_attack so attacks appear in val/test
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X_all, y_attack_all, test_size=args.test_size, random_state=args.seed, stratify=y_attack_all
    )
    # From remaining, split val
    val_frac = args.val_size / (1.0 - args.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, random_state=args.seed, stratify=y_tmp
    )

    # Train set for fitting AE: benign only
    X_train_benign = X_train[y_train == 0]
    if len(X_train_benign) < 1000:
        print(f"[WARN] Only {len(X_train_benign)} benign samples in train after split/cleaning. Consider using more data.")

    # Standardize using benign-only train statistics (common in anomaly detection)
    scaler = StandardScaler()
    scaler.fit(X_train_benign)

    X_train_b = scaler.transform(X_train_benign).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    # Torch tensors
    X_train_t = torch.from_numpy(X_train_b)
    X_val_t = torch.from_numpy(X_val_s)
    y_val_t = torch.from_numpy(y_val.astype(np.int64))
    X_test_t = torch.from_numpy(X_test_s)
    y_test_np = y_test.astype(np.int64)

    hidden = tuple(int(x.strip()) for x in args.hidden.split(",") if x.strip())
    cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden=hidden,
        latent_dim=args.latent_dim,
        dae_noise_std=args.dae_noise_std,
        vae_beta=args.vae_beta,
        patience=args.patience,
    )

    train_loader = DataLoader(
        TensorDataset(X_train_t),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )

    in_dim = X_train_t.shape[1]
    kinds = ["ae", "dae", "vae"] if args.model == "all" else [args.model]

    results = []
    for kind in kinds:
        if kind == "vae":
            model = VAE(in_dim=in_dim, hidden=list(cfg.hidden), latent_dim=cfg.latent_dim)
        else:
            model = AE(in_dim=in_dim, hidden=list(cfg.hidden), latent_dim=cfg.latent_dim)

        train_info = train_ae_like(model, train_loader, (X_val_t, y_val_t), cfg, kind=kind)

        # Choose threshold on validation set (maximize F1)
        val_scores = score_model(model, X_val_t, cfg, kind=kind)
        th, best_f1_val = choose_threshold_max_f1(val_scores, y_val)

        # Evaluate on test
        test_scores = score_model(model, X_test_t, cfg, kind=kind)
        m = metrics_from_scores(test_scores, y_test_np, th)

        row = {
            "model": kind,
            "val_best_f1": best_f1_val,
            "threshold": th,
            **train_info,
            **m,
        }
        results.append(row)

        print("\n==============================")
        print(f"Model: {kind.upper()}")
        print(f"Features: {in_dim} | Train benign: {len(X_train_benign)} | Val: {len(X_val)} | Test: {len(X_test)}")
        print(f"Threshold (from VAL, max F1): {th:.6f} | Val F1*: {best_f1_val:.4f}")
        print(f"ROC-AUC: {row['roc_auc']:.4f} | PR-AUC: {row['pr_auc']:.4f} | Test F1: {row['f1']:.4f}")
        print(f"Confusion (TN FP FN TP): {int(row['tn'])} {int(row['fp'])} {int(row['fn'])} {int(row['tp'])}")
        print(f"TPR: {row['tpr']:.4f} | FPR: {row['fpr']:.4f}")
        print("==============================\n")

    # Summary table
    out_df = pd.DataFrame(results).sort_values(by="pr_auc", ascending=False)
    print("\n=== Summary (sorted by PR-AUC) ===")
    cols = ["model", "roc_auc", "pr_auc", "f1", "tpr", "fpr", "threshold", "val_best_f1", "best_val_mean_benign_recon"]
    print(out_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()