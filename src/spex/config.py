"""Training configuration and the two-stage SPEX recipe read from configs/<dataset>.yaml."""

from dataclasses import asdict, dataclass, fields, replace
import math
from pathlib import Path

import yaml

MODEL_NAMES = ("timebase", "spex")


@dataclass
class TrainConfig:
    """One training run (stage 1 = TimeBase backbone, stage 2 = SPEX on top of the frozen backbone)."""

    dataset: str = "ETTh1"
    data_path: str = "data/ETTh1.csv"
    save_dir: str = "checkpoints"
    model: str = "spex"
    seq_len: int = 720
    pred_len: int = 96
    # TimeBase backbone
    period: int = 24             # segment length P
    basis_num: int = 6           # number of bases R
    period_norm: bool = True     # subtract the per-phase mean
    individual: bool = False     # separate basis/forecast maps per variable
    orth_weight: float = 0.0     # weight of the orthogonality loss on the basis
    # correction branch (stage 2)
    d_model: int = 64
    p1: float = 0.1              # DropEdge probability in CrossV
    p2: float = 0.1              # DropNeuron probability in CrossV
    hidden_ratio: float = 0.75   # C' = int(hidden_ratio * C)
    ffn_ratio: float = 2.0
    dropout: float = 0.1
    week_days: int = 0           # K, segments per long cycle (day x week block); 0 = off
    week_rank: int = 2           # R_w, number of typical weeks
    # optimisation
    batch_size: int = 64
    lr: float = 0.02             # backbone learning rate (schedule reference)
    mix_lr: float = 0.0          # > 0: separate learning rate for the stage-2 parameters
    weight_decay: float = 0.0
    epochs: int = 30
    warmup_epochs: int = 2
    patience: int = 5
    min_delta: float = 1e-5
    lr_schedule: str = "type3"
    grad_clip: float = 0.0
    seed: int = 2021
    init_from: str = ""          # checkpoint whose backbone weights are loaded (stage 2)
    freeze_backbone: bool = False
    # data / runtime
    scale: bool = True
    target_cols: list[str] | None = None
    num_workers: int = 0
    device: str = "auto"

    def validate(self):
        if self.model not in MODEL_NAMES:
            raise ValueError(f"model must be one of {MODEL_NAMES}")
        for name in ("seq_len", "pred_len", "period", "basis_num", "d_model", "batch_size", "epochs", "patience"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("week_days", "week_rank", "warmup_epochs", "num_workers", "seed"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("lr", "mix_lr", "weight_decay", "min_delta", "orth_weight", "grad_clip", "hidden_ratio",
                     "ffn_ratio"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        for name in ("p1", "p2", "dropout"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.lr_schedule not in ("type3", "cosine"):
            raise ValueError("lr_schedule must be type3 or cosine")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if self.freeze_backbone and (self.model != "spex" or not self.init_from or not self.mix_lr):
            raise ValueError("freeze_backbone needs model=spex, init_from and mix_lr > 0")
        return self

    def model_kwargs(self, num_vars):
        names = ["seq_len", "pred_len", "period", "basis_num", "period_norm", "individual"]
        if self.model == "spex":
            names += ["d_model", "p1", "p2", "hidden_ratio", "ffn_ratio", "dropout", "week_days", "week_rank"]
        return {"num_vars": num_vars, **{name: getattr(self, name) for name in names}}

    def to_dict(self):
        return asdict(self)


def config_from_dict(values):
    unknown = set(values) - {f.name for f in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
    return TrainConfig(**values).validate()


# Shared by every dataset (official TimeBase training schedule; stage-2 branch settings of SPEX).
COMMON = {"epochs": 30, "patience": 5, "lr_schedule": "type3", "weight_decay": 0.0, "grad_clip": 0.0,
          "period_norm": True}
STAGE2 = {"d_model": 64, "mix_lr": 5e-4, "week_rank": 2}


def load_recipe(path):
    """Read configs/<dataset>.yaml (dataset, data path, long cycle, DropFusion p1/p2, per-horizon backbone)."""
    recipe = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    recipe["horizons"] = {int(h): v for h, v in recipe["horizons"].items()}
    return recipe


def stage_configs(recipe, pred_len, seed, save_dir="checkpoints", device="auto", **extra):
    """Return (stage-1 config, function building the stage-2 config from the stage-1 checkpoint)."""
    if pred_len not in recipe["horizons"]:
        raise ValueError(f"{recipe['dataset']}: no settings for S = {pred_len} (have {sorted(recipe['horizons'])})")
    h = recipe["horizons"][pred_len]
    base = dict(dataset=recipe["dataset"], data_path=recipe["data_path"], seq_len=recipe.get("seq_len", 720),
                pred_len=pred_len, seed=seed, device=device, individual=recipe.get("individual", False),
                period=h["period"], basis_num=h["basis_num"], batch_size=h["batch_size"], lr=h["lr"],
                orth_weight=h["orth_weight"], **COMMON, **extra)
    stage1 = TrainConfig(model="timebase", save_dir=f"{save_dir}/{recipe['dataset']}/stage1", **base).validate()
    # K = segments per long cycle; the block is used when the window holds at least two long cycles.
    k = recipe["long_cycle"] // h["period"] if recipe.get("long_cycle") else 0
    week_days = k if k and stage1.seq_len // h["period"] // k >= 2 else 0

    def stage2(checkpoint):
        return replace(TrainConfig(model="spex", save_dir=f"{save_dir}/{recipe['dataset']}/stage2", **base),
                       p1=recipe["p1"], p2=recipe["p2"], week_days=week_days, init_from=str(checkpoint),
                       freeze_backbone=True, **STAGE2).validate()

    return stage1, stage2
