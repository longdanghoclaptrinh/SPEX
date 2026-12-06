# SPEX: Sparse Pattern EXtraction with Cross-Variable Dependency for Long-Term Load Forecasting

SPEX is a lightweight model for multivariate long-term time-series forecasting, designed for electricity load data.
It forecasts in a compressed space of daily patterns rather than on raw time steps:

1. Each variable's input window is reshaped into a **day × hour matrix** and compressed into a few
   "typical days" (a TimeBase backbone).
2. A small **cross-variable branch** corrects these typical days using the other variables (for example, load
   responding to temperature).
3. A **day × week interaction block** adds weekday effects (weekdays versus weekends) by multiplying the daily
   shape with "typical weeks" built from the last few weeks. It needs no calendar features.

Results (input length 720, horizons 96–720, 3 seeds, 10 datasets):

- **Lower MSE than its TimeBase backbone on all 10 datasets**: −11.0% on HanoiLoad, −7.4% on Panama, −6.6% on
  Electricity.
- **Best average MSE among 11–15 compared models on ETTm1, Weather and Panama**. On ETTh2, Traffic and HanoiLoad,
  stronger baselines (FITS, PatchTST, TQNet) remain more accurate.
- **Fast on CPU**: 2.71 ms per sample on one CPU thread on Electricity (321 variables), the 3rd fastest of 15 models
  there. SPEX has 191K parameters and 39.5M MACs.

![SPEX architecture](docs/figures/spex_architecture.png)

## Method

For each variable $i$, the normalised window is cut into $N$ segments of length $P$ (one day), giving
$\tilde{\mathbf{X}}^{(i)} \in \mathbb{R}^{P\times N}$ (rows = hour of day, columns = days).

| Step | Equation | Shape |
|---|---|---|
| Basis extraction (TimeBase) | $\mathbf{E} = \tilde{\mathbf{X}}\mathbf{W}_B + \mathbf{b}_B$ | $P \times R$ |
| Cross-variable correction | $\mathbf{E}' = \mathbf{E} + \Delta\mathbf{E}$, with $\Delta\mathbf{E}$ from Embed → CrossV → IntraV → Projection | $P \times R$ |
| Segment forecasting | $\hat{\mathbf{Y}} = \mathbf{E}'\mathbf{W}_F + \mathbf{b}_F$ | $P \times N'$ |
| Typical weeks (W1) | $\mathbf{E}_w = \mathbf{X}_w\mathbf{W}_{Bw} + \mathbf{b}_{Bw}$, where each column of $\mathbf{X}_w$ is one of the last $W$ weeks | $KP \times R_w$ |
| Day × week interaction (W2) | $\Delta\hat{\mathbf{Y}} = \sum_{s}(\mathbf{E}'\mathbf{Q}_s)\odot(\mathbf{M}_s\mathbf{S})$ | $P \times N'$ |
| Output | $\hat{\mathbf{Y}} + \Delta\hat{\mathbf{Y}}$ + phase mean, flattened to $S$ steps | $S$ |

Notation:

- $\mathbf{M}_s$ ($P \times K$) is column $s$ of $\mathbf{E}_w$ reshaped into one typical week, one column per weekday.
- $\mathbf{S} \in \{0,1\}^{K\times N'}$ is a fixed matrix that assigns each future day to its weekday. Weekdays are
  counted from the end of the window, so no calendar input is needed.
- $\odot$ multiplies element-wise. Hour $p$ of a future day is matched with hour $p$ of the same weekday, so the
  weekday adjustment scales with the shape of the day.

Building blocks:

- **CrossV** mixes the $C$ variables through $C \to C' \to C$ (with $C' = \lfloor 0.75C \rfloor$). It is regularised
  with DropFusion: DropEdge ($p_1$) on the weights and DropNeuron ($p_2$) on the outputs.
- **IntraV** is a feed-forward network shared by all variables.

Training has two stages:

- **Stage 1** trains the TimeBase backbone ($\mathbf{W}_B$, $\mathbf{W}_F$).
- **Stage 2** freezes the backbone and trains only the correction branch and the day × week block.

The projection layer and $\mathbf{Q}_s$ start at zero. At the start of stage 2, SPEX therefore reproduces its
backbone exactly, and the new parts only learn corrections.

## Installation

```bash
git clone https://github.com/longdanghoclaptrinh/SPEX.git
cd SPEX
pip install -r requirements.txt      # Python >= 3.10; PyTorch 2.x (CPU or CUDA)
```

All ten datasets are included in [`data/`](data/README.md).

## Usage

Train both stages and print test metrics. Settings for each dataset are in [`configs/`](configs/):

```bash
python scripts/train.py --dataset ETTh1 --horizons 96 --seeds 2021          # one run
python scripts/train.py --dataset Electricity --device cuda                 # all horizons, seeds 2021-2023
```

Re-evaluate a saved checkpoint:

```bash
python scripts/evaluate.py checkpoints/ETTh1/stage2/<run>/best.pt
```

Measure single-thread CPU latency:

```bash
python scripts/benchmark.py --dataset Electricity --pred_len 720
```

Run the tests:

```bash
python -m pytest
```

Use the model directly:

```python
import torch
from spex import SPEX

model = SPEX(num_vars=321, seq_len=720, pred_len=96, period=24, basis_num=6, week_days=7)
y = model(torch.randn(8, 321, 720))   # [batch, variables, time] -> [8, 321, 96]
```

## Results

Results use input length $L = 720$ and horizons $S \in \{96, 192, 336, 720\}$ ($\{96, 192, 336\}$ for VNLoad).
Values are the average MSE over horizons on z-scored data, taken as the mean over seeds 2021–2023. Lower is better.

| Dataset | C | **SPEX** | TimeBase | SPEX vs TimeBase | Best other model | SPEX rank |
|---|---:|---:|---:|---:|---|---:|
| ETTh1 | 7 | **0.4085** | 0.4105 | −0.5% | SparseTSF† 0.4068 | 2 / 15 |
| ETTh2 | 7 | **0.3568** | 0.3627 | −1.6% | FITS† 0.3340 | 5 / 15 |
| ETTm1 | 7 | **0.3536** | 0.3674 | −3.8% | PatchTST† 0.3548 | **1 / 15** |
| ETTm2 | 7 | **0.2513** | 0.2539 | −1.0% | CycleNet/Linear 0.2487 | 3 / 15 |
| Weather | 21 | **0.2183** | 0.2195 | −0.6% | TimeBase 0.2195 | **1 / 15** |
| Electricity | 321 | **0.1576** | 0.1688 | −6.6% | CycleNet/MLP 0.1572 | 3 / 15 |
| Traffic | 862 | **0.4132** | 0.4184 | −1.2% | PatchTST† 0.3940 | 7 / 15 |
| Panama | 13 | **0.4116** | 0.4445 | −7.4% | TQNet 0.4183 | **1 / 11** |
| HanoiLoad | 10 | **0.3251** | 0.3654 | −11.0% | TQNet 0.2989 | 4 / 8 |
| VNLoad | 11 | **0.6362** | 0.6537 | −2.7% | FITS 0.6330 | 3 / 11 |

How the baselines were obtained:

- **Trained by us** with official hyperparameters and the same seeds: TimeBase, CycleNet (Linear and MLP), TQNet and
  GTR on every dataset (GTR is not listed on HanoiLoad, where its runs are incomplete). On Panama, HanoiLoad and VNLoad, every model was trained by us.
- **Reported numbers (†)** come from Table 10 of the TimeBase paper, under the same $L = 720$ protocol. These cover
  SparseTSF, FITS, PatchTST, iTransformer, TimeMixer, TimesNet, FEDformer, Autoformer and Informer on ETT, Weather,
  Electricity and Traffic.

Full per-model tables, the per-horizon MSE/MAE (± std) and per-run values are in
[`docs/results.md`](docs/results.md) and [`results/spex_test_metrics.csv`](results/spex_test_metrics.csv).

### Effect of the day × week block

This table compares the average MSE of SPEX trained with and without the block, under identical settings:

| | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather | Electricity | Traffic | Panama | HanoiLoad | VNLoad |
|---|---|---|---|---|---|---|---|---|---|---|
| without block | 0.4072 | 0.3546 | 0.3537 | 0.2520 | 0.2179 | 0.1601 | 0.4129 | 0.4195 | 0.3294 | 0.6346 |
| with block | 0.4085 | 0.3568 | 0.3536 | 0.2513 | 0.2183 | **0.1576** | 0.4132 | **0.4116** | **0.3251** | 0.6362 |
| change | +0.3% | +0.6% | −0.0% | −0.3% | +0.2% | **−1.6%** | +0.1% | **−1.9%** | **−1.3%** | +0.3% |

The block helps on hourly load data with a weekly cycle: Electricity, Panama and HanoiLoad. On the other datasets the
results are about the same. It adds only a few hundred parameters, but makes inference about 1.3–1.8× slower.

### Accuracy versus speed

Accuracy versus speed on Electricity (321 variables). Each point is a model's average MSE against its CPU latency for
one sample. Pareto plots for the other datasets are in [`docs/figures/`](docs/figures/).

![Pareto plot, Electricity](docs/figures/pareto_Electricity.png)

Efficiency on Electricity ($C = 321$, $L = S = 720$), measured for one sample on one CPU thread:

| Model | Parameters | MACs | Latency (ms) |
|---|---:|---:|---:|
| TimeBase | 0.4K | 2.8M | 1.02 |
| SparseTSF | 0.9K | 12.7M | 2.39 |
| **SPEX** | **191K** | **39.5M** | **2.71** |
| CycleNet/Linear | 573K | 166M | 6.64 |
| CycleNet/MLP | 792K | 237M | 7.88 |
| TQNet | 3.4M | 1.22G | 24.71 |
| iTransformer | 5.5M | 2.10G | 46.48 |
| PatchTST | 8.7M | 16.1G | 928.74 |

## Repository layout

```
configs/           per-dataset recipes: long cycle, DropFusion p1/p2, per-horizon backbone settings
data/              the ten datasets (see data/README.md)
src/spex/
  models/spex.py       SPEX and the day x week interaction block
  models/timebase.py   TimeBase backbone (stage 1)
  layers/              CrossV (DropFusion) and IntraV blocks
  data/, engine/       windowing and splits, training loop, early stopping
  config.py            training configuration and the two-stage recipe
  experiment.py        train / evaluate one configuration
scripts/           train.py (two stages), evaluate.py, benchmark.py
results/           per-run test metrics of the reported SPEX models
docs/              figures and detailed result tables
tests/             unit tests
```

## Acknowledgements

The backbone follows TimeBase (Huang et al., ICML 2025), and the baselines use their official implementations and
hyperparameters. The datasets come from the sources listed in [`data/README.md`](data/README.md).

## License

MIT. See [LICENSE](LICENSE).
