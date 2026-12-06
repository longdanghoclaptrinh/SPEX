# Datasets

All ten datasets used in the experiments are included, so no download is needed.

| File | Dataset | Variables | Frequency | Source |
| --- | --- | ---: | --- | --- |
| `ETTh1.csv`, `ETTh2.csv` | ETTh1, ETTh2 | 7 | 1 hour | [ETDataset](https://github.com/zhouhaoyi/ETDataset) (benchmark copy from [Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library)) |
| `ETTm1.csv`, `ETTm2.csv` | ETTm1, ETTm2 | 7 | 15 min | same as above |
| `weather.csv` | Weather | 21 | 10 min | [Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library) |
| `electricity.csv.gz` | Electricity | 321 | 1 hour | [Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library) |
| `traffic.csv.gz` | Traffic | 862 | 1 hour | [Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library) |
| `panama.csv` | Panama | 13 | 1 hour | [Mendeley Data byx7sztj59](https://data.mendeley.com/datasets/byx7sztj59) (national load + weather of 3 cities, 2015–2020; 3 categorical calendar columns removed) |
| `hanoi_load.csv` | HanoiLoad | 10 | 1 hour | Electricity load of Hanoi (EVN), January 2020 – May 2025, with weather variables |
| `vn_load.csv` | VNLoad | 11 | 1 hour | Electricity load in Vietnam with weather variables (calendar columns removed); 5 040 steps |

`electricity.csv.gz` and `traffic.csv.gz` are gzip-compressed to stay under GitHub's file-size limit; the loader
reads them directly (no need to decompress).

## How the loader uses the files

- Text timestamp columns are dropped; every remaining numeric column is forecast (multivariate in, multivariate out).
- Splits in time order: ETTh 8 640 / 2 880 / 2 880 rows, ETTm 34 560 / 11 520 / 11 520 rows, every other dataset
  70% / 10% / 20%.
- A z-score scaler is fitted on the training split only; MSE/MAE are reported on this standardised scale.
- Each checkpoint stores the SHA-256 of its CSV, and `scripts/evaluate.py` refuses a different file.
