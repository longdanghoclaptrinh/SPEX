"""Train SPEX in two stages and report test MSE/MAE.

Stage 1 trains the TimeBase backbone; stage 2 loads it, freezes it and trains the cross-variable correction branch
and the day x week block. Settings come from configs/<dataset>.yaml.

Examples:
    python scripts/train.py --dataset ETTh1 --horizons 96 --seeds 2021
    python scripts/train.py --dataset Electricity --device cuda          # S = 96, 192, 336, 720; seeds 2021-2023
"""

import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from spex.config import load_recipe, stage_configs  # noqa: E402
from spex.experiment import train  # noqa: E402

CONFIGS = sorted(p.stem for p in (Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, choices=CONFIGS)
    parser.add_argument("--horizons", type=int, nargs="+", default=None, help="default: every horizon in the config")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2021, 2022, 2023])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--output", default=None, help="results JSON (default: runs/<dataset>.json)")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    recipe = load_recipe(Path("configs") / f"{args.dataset}.yaml")
    horizons = args.horizons or sorted(recipe["horizons"])
    output = Path(args.output or f"runs/{args.dataset}.json")
    results = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
    for horizon in horizons:
        for seed in args.seeds:
            stage1, stage2 = stage_configs(recipe, horizon, seed, args.save_dir, args.device)
            print(f"\n===== {args.dataset} S={horizon} seed={seed}: stage 1 (TimeBase backbone) =====", flush=True)
            ckpt1, s1 = train(stage1)
            print(f"\n===== {args.dataset} S={horizon} seed={seed}: stage 2 (SPEX) =====", flush=True)
            ckpt2, s2 = train(stage2(ckpt1))
            results[f"S{horizon}_seed{seed}"] = {"pred_len": horizon, "seed": seed,
                                                 "timebase": {"mse": s1["mse"], "mae": s1["mae"]},
                                                 "spex": {"mse": s2["mse"], "mae": s2["mae"]},
                                                 "checkpoint": str(ckpt2)}
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n{args.dataset}: test metrics (mean over seeds)")
    print(f"{'S':>5} {'TimeBase MSE':>13} {'SPEX MSE':>9} {'SPEX MAE':>9}")
    for horizon in horizons:
        rows = [r for r in results.values() if r["pred_len"] == horizon and r["seed"] in args.seeds]
        tb, mse, mae = (statistics.mean(r[m][k] for r in rows) for m, k in
                        (("timebase", "mse"), ("spex", "mse"), ("spex", "mae")))
        print(f"{horizon:>5} {tb:13.4f} {mse:9.4f} {mae:9.4f}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
