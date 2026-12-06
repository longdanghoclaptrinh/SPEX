"""Re-evaluate a saved best.pt on its test split (scaler and columns are taken from the checkpoint).

Example: python scripts/evaluate.py checkpoints/ETTh1/stage2/<run>/best.pt
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spex.experiment import evaluate_checkpoint  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--data_path", default=None, help="relocated CSV (must be byte-identical)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    metrics = evaluate_checkpoint(args.checkpoint, data_path=args.data_path, device=args.device)
    print(f"Test MSE={metrics['mse']:.6f} MAE={metrics['mae']:.6f}")


if __name__ == "__main__":
    main()
