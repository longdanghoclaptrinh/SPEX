"""Train one configuration end to end, and re-evaluate a saved checkpoint."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import yaml

from .config import config_from_dict
from .data.dataset import TimeSeriesDataset, get_dataloaders
from .engine.trainer import EarlyStopping, evaluate, run_epoch, set_lr
from .models import build_model


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu or install a CUDA build of PyTorch")
    return torch.device(name)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_backbone(model, path):
    """Stage 2: load the stage-1 TimeBase weights; every other parameter must belong to the new branch."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state.get("model_state_dict", state), strict=False)
    branch = {n for n, p in model.named_parameters() if id(p) in {id(q) for q in model.mix_parameters()}}
    if unexpected or set(missing) - branch:
        raise ValueError(f"init_from does not match the backbone: missing={missing}, unexpected={unexpected}")


def train(config, verbose=True):
    """Adam on MSE (+ orthogonality loss), early stopping on validation MSE, test metrics of the best epoch."""
    config.validate()
    set_seed(config.seed)
    device = resolve_device(config.device)
    train_loader, val_loader, test_loader, num_vars = get_dataloaders(
        config.data_path, config.seq_len, config.pred_len, config.batch_size, config.num_workers,
        config.target_cols, config.scale, verbose=verbose, dataset_name=config.dataset, device=device)
    model = build_model(config.model, **config.model_kwargs(num_vars)).to(device)
    if config.init_from:
        _load_backbone(model, config.init_from)
    if config.freeze_backbone:
        trainable = {id(p) for p in model.mix_parameters()}
        for p in model.parameters():
            p.requires_grad_(id(p) in trainable)
    if verbose:
        print(f"{config.model} | {config.dataset} | L={config.seq_len} S={config.pred_len} seed={config.seed} | "
              f"device={device} | trainable parameters={model.count_parameters():,}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(config.save_dir) / f"{config.dataset}_L{config.seq_len}_S{config.pred_len}_seed{config.seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    metadata = {"config": config.to_dict(), "model_kwargs": config.model_kwargs(num_vars),
                "feature_columns": train_loader.dataset.columns, "scaler": train_loader.dataset.scaler_state(),
                "split_counts": list(train_loader.dataset.split_counts),
                "data_sha256": file_sha256(config.data_path)}
    checkpoint = run_dir / "best.pt"
    early = EarlyStopping(config.patience, config.min_delta, checkpoint, metadata)
    criterion = nn.MSELoss()
    groups = model.parameters()
    if config.mix_lr and hasattr(model, "mix_parameters"):
        mix = model.mix_parameters()
        mix_ids = {id(p) for p in mix}
        groups = [{"params": [p for p in model.parameters() if id(p) not in mix_ids], "base_lr": config.lr},
                  {"params": mix, "base_lr": config.mix_lr}]
        if config.freeze_backbone:
            groups = groups[1:]
    optimizer = optim.Adam(groups, lr=config.lr, weight_decay=config.weight_decay)
    history = []
    start = time.perf_counter()
    if config.init_from:   # epoch 0 = the loaded backbone: kept if the new branch never improves validation loss
        early(run_epoch(model, val_loader, criterion, device=device)["loss"], model, 0)
    for epoch in range(config.epochs):
        lr = set_lr(optimizer, epoch, config.lr, config.epochs, config.warmup_epochs, config.lr_schedule)
        train_m = run_epoch(model, train_loader, criterion, optimizer, device, config.orth_weight, config.grad_clip)
        val_m = run_epoch(model, val_loader, criterion, device=device)
        history.append({"epoch": epoch + 1, "lr": lr, **{f"train_{k}": v for k, v in train_m.items()},
                        **{f"val_{k}": v for k, v in val_m.items()}})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if verbose:
            print(f"Epoch {epoch + 1:3}/{config.epochs} | lr={lr:.2e} | train_loss={train_m['loss']:.6f} | "
                  f"val_loss={val_m['loss']:.6f}")
        if early(val_m["loss"], model, epoch + 1):
            break
    seconds = time.perf_counter() - start
    early.load_best(model)
    metrics = evaluate(model, test_loader, device)
    summary = {"dataset": config.dataset, "model": config.model, "seq_len": config.seq_len,
               "pred_len": config.pred_len, "seed": config.seed, "mse": metrics["mse"], "mae": metrics["mae"],
               "best_epoch": early.best_epoch, "best_val_loss": early.best_loss, "train_seconds": round(seconds, 3),
               "checkpoint": str(checkpoint)}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(f"Test MSE={metrics['mse']:.6f} MAE={metrics['mae']:.6f}  ({checkpoint})")
    return checkpoint, summary


def evaluate_checkpoint(path, data_path=None, batch_size=None, device="auto"):
    """Rebuild model and preprocessing from best.pt (no refitting) and report test MSE/MAE."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format_version") != 1:
        raise ValueError("Expected a best.pt checkpoint written by scripts/train.py")
    values = dict(ckpt["config"])
    values.update({k: v for k, v in dict(data_path=data_path, batch_size=batch_size, device=device).items() if v})
    config = config_from_dict(values)
    if file_sha256(config.data_path) != ckpt["data_sha256"]:
        raise ValueError("CSV differs from the training data (SHA-256 mismatch)")
    dataset = TimeSeriesDataset(config.data_path, config.seq_len, config.pred_len, "test", config.target_cols,
                                config.scale, dataset_name=config.dataset, scaler_state=ckpt["scaler"],
                                expected_columns=ckpt["feature_columns"])
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    dev = resolve_device(config.device)
    model = build_model(config.model, **ckpt["model_kwargs"]).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    return evaluate(model, loader, dev)
