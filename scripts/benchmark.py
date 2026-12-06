"""Measure SPEX size and single-thread CPU inference latency (one sample, L = 720).

Example: python scripts/benchmark.py --dataset Electricity --pred_len 720
"""

import argparse
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from spex.config import load_recipe, stage_configs  # noqa: E402
from spex.data.dataset import TimeSeriesDataset  # noqa: E402
from spex.models import build_model  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pred_len", type=int, default=720)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    recipe = load_recipe(Path("configs") / f"{args.dataset}.yaml")
    pred_len = args.pred_len if args.pred_len in recipe["horizons"] else max(recipe["horizons"])
    _, stage2 = stage_configs(recipe, pred_len, 2021, device="cpu")
    config = stage2("none")
    num_vars = TimeSeriesDataset(config.data_path, config.seq_len, pred_len, "test",
                                 dataset_name=config.dataset).num_vars
    model = build_model("spex", **config.model_kwargs(num_vars)).eval()
    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, num_vars, config.seq_len)
    with torch.inference_mode():
        for _ in range(50):
            model(x)
        times = []
        for _ in range(args.rounds):
            start = time.perf_counter()
            for _ in range(args.repeats):
                model(x)
            times.append((time.perf_counter() - start) / args.repeats * 1e3)
    print(f"{args.dataset}: C={num_vars}, L={config.seq_len}, S={pred_len} | parameters={params:,} | "
          f"latency (1 CPU thread, batch 1) = {statistics.median(times):.3f} ms")


if __name__ == "__main__":
    main()
