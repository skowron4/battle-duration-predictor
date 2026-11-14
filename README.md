# World of Tanks Battle Duration Predictor

![Python](https://img.shields.io/badge/Python-3.13-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C) ![Polars](https://img.shields.io/badge/Polars-Lazy_Execution-CD792C) ![Domain](https://img.shields.io/badge/Domain-Tabular_ML_%26_Regression-blue) ![Platform](https://img.shields.io/badge/Platform-Linux_x86__64_%7C_CUDA_12.1-76B900)

## Technical Abstract

This project implements a tabular data processing and regression pipeline designed to predict the duration of World of Tanks matches (in seconds) strictly from initial team vehicle compositions and map geometry. Processing raw telemetry from the 10-million-battle Tomato.gg dataset (`goldflag/10-million-world-of-tanks-battles-from-tomato-gg`), the system reconstructs unindexed battle instances using streaming Polars lazy execution and enforces a 12-predicate domain consistency verification pass. The modeling tier evaluates per-map classical regressors (SVR, XGBoost) against custom PyTorch Deep & Cross Network (DCN-v1) architectures trained with robust loss formulations (Cauchy and Huber) and automated hyperparameter optimization via Optuna.

## System Architecture & Pipeline

The architecture is decoupled into four deterministic stages: raw data ingestion, streaming ETL and validation, feature aggregation, and model training/evaluation.

### 1. Data Ingestion (`main.py`, `tomato_parser.py`)
* Authenticates against the Kaggle API (`kaggle.api.kaggle_api_extended.KaggleApi`) to fetch the unindexed `tomato.csv` dataset into `./data/`.
* Skips network I/O if local raw or parsed artifacts already exist on disk.

### 2. Streaming Battle Reconstruction & Validation (`tomato_parser.py`)
Because the raw dataset stores one row per player per battle without a unique primary battle key, `scan_with_validation()` reconstructs match boundaries in $O(N)$ time using a Polars `LazyFrame`:
* **Run-Length Grouping (`half_id`):** Tracks state transitions across consecutive rows where `display_name`, `duration`, or `battle_time` changes (`ne(shift())`, `fill_null(True)`, `cum_sum()`, marked with `set_sorted()`).
* **Cardinality Filtering:** Retains only contiguous groups where `pl.len().over(half_id) % 30 == 0`, enforcing standard 15v15 match size constraints.
* **Primary Key Assignment:** Generates deterministic `battle_id = pl.arange(0, pl.len()) // 30` with `set_sorted()` optimization flags for downstream query planning.
* **Domain Invariant Verification:** Applies 12 zero-tolerance consistency predicates across Team 1 (`spawn == 1`) and Team 2 (`spawn == 2`) to purge corrupted telemetry before sinking to `./data/parsed_tomato.csv` via `LazyFrame.sink_csv()`:
  * Global and per-team `won` sums must reside in $\{0, 15\}$ (accounting for wins, losses, and draws).
  * Matchmaking weight parity: summed vehicle `tier` across Team 1 must equal Team 2.
  * Damage conservation: each team's total `damage` cannot exceed the opposing team's summed `max_health`.
  * Assist bounds: each team's `spotting_assist` and `tracking_assist` cannot exceed its own total `damage`.
  * Hit registration parity: Team 1 `penetrations` must strictly equal Team 2 `penetrations_received` (and vice versa).

### 3. Feature Engineering & Aggregation (`tomato_parser.py`)
Provides three granularity transformations reducing 30 player rows into a single battle vector:
* `p_row_to_battle_full`: Sorts rosters by `battle_id`, `spawn`, `tier` (descending), and tactical class (`{'HT': 0, 'MT': 1, 'TD': 2, 'LT': 3, 'SPG': 4}` via `replace_strict`), projecting 30 discrete tank-ID columns (`t1_1..t1_15`, `t2_1..t2_15`).
* `p_row_to_battle_agg_class`: Collapses rosters into 10 class-count features (`t{1,2}_{HT,MT,LT,TD,SPG}`) plus `tier_min` and `tier_max`.
* `p_row_to_battle_agg_class_tier`: Projects a 40-dimensional sparse count vector representing team, tier (`range(8, 12)`), and class intersections (`t{team}_{tier}_{class}`), exported as `replays_data_agg_class_tier.csv` for model consumption.

### 4. Exploratory Query Engine (`data_exploration.py`)
* Executes 7 concurrent Polars lazy aggregations via a single `pl.collect_all()` barrier (analyzing nation distributions, vehicle class ratios across tiers, mean duration per map/tier, and spawn-side winrate asymmetries `|T1 - T2|`).

## Engineering & Performance Highlights

### Deep & Cross Network (DCN-v1) Topology
Implemented in PyTorch (`pred_model_V.py`, `pred_model_VI.py`), the `DCNModel` captures explicit bounded-degree feature interactions across sparse vehicle count vectors alongside dense continuous representations:
* **Input Layer:** Concatenates a learned categorical map representation (`nn.Embedding(n_maps, embed_dim)`) with `StandardScaler`-normalized 40-dimensional numerical vehicle counts (`cross_in = num_features + embed_dim`).
* **Cross Network Branch (`CrossNetwork`):** Stacks $L$ vector-weight `CrossLayer` modules. Each layer computes explicit polynomial interactions while preserving the base input vector $x_0$ with $O(d)$ parameter complexity per layer:
  $$x_{l+1} = x_0 \cdot \left(\sum x_l \odot w_l\right) + b_l + x_l$$
  where $w_l, b_l \in \mathbb{R}^d$ are learnable parameters.
* **Deep Network Branch:** Parallel Multi-Layer Perceptron (`nn.Sequential`) comprising $N$ blocks of `[nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout]`.
* **Combination Head:** Concatenates outputs from both branches (`torch.cat([x_cross, x_deep])`) into a final linear projection `nn.Linear(units[-1] + cross_in, 1)`.

### Modeling Paradigms & Loss Formulations
The repository evaluates three distinct architectural trade-offs across dedicated pipelines:
1. **Per-Map Classical Baselines (`pred_model.py`):** Partitions the dataset by `map_id` (enforcing minimum thresholds of 50 train and 10 test samples per map) and fits independent `sklearn.svm.SVR` (on scaled features) and `xgboost.XGBRegressor` (on unscaled features, `n_jobs=-1`, `reg:squarederror`, early stopping at 10 rounds) models.
2. **Per-Map DCN with Cauchy Loss (`pred_model_V.py`):** Fits isolated DCN-v1 instances per map using a custom Lorentzian/Cauchy loss function to suppress heavy-tailed battle duration outliers (e.g., early base captures or 15-minute draws):
   $$\mathcal{L}_{\text{Cauchy}}(y, \hat{y}) = \frac{1}{N} \sum_{i=1}^{N} \ln\left(1 + \left(\frac{\hat{y}_i - y_i}{c}\right)^2\right)$$
   where scale parameter $c \in [0.5, 5.0]$ is co-optimized by Optuna.
3. **Global DCN with Entity Embeddings & Huber Loss (`pred_model_VI.py`):** Replaces isolated per-map models with a single global architecture trained across all maps simultaneously. Utilizes `nn.HuberLoss(delta=huber_delta)` ($\delta \in [10.0, 90.0]$) and `optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)` to terminate underperforming hyperparameter trials early.

### Memory Management & Device Execution
* **Out-of-Core ETL:** `pl.scan_csv` combined with `LazyFrame.sink_csv` processes multi-gigabyte raw CSV telemetry in streaming chunks without materializing the full 10M-battle table in host RAM.
* **Zero-Overhead GPU Batching:** In `pred_model_V.py` and `pred_model_VI.py`, pre-split training and validation arrays are cast to `torch.Tensor` and pinned directly in VRAM (`DEVICE = "cuda"`), utilizing manual index slicing over shuffled index permutations rather than `torch.utils.data.DataLoader` multiprocessing queues to eliminate CPU-to-GPU PCIe transfer bottlenecks during small-tensor tabular epochs.

## Build & Usage

### Prerequisites
* Linux `x86_64` with NVIDIA Driver supporting CUDA 12.1 (required by locked `torch==2.5.1+cu121` wheel).
* Python `3.13.*` and `uv` package manager (`>=0.9.16`).
* Kaggle API credentials configured at `~/.kaggle/kaggle.json`.

### Environment Setup
```bash
# Synchronize locked virtual environment (Polars, PyTorch cu121, XGBoost, Optuna, Scikit-Learn)
uv sync

# Install visualization and dataframe bridge dependencies required by exploration/reporting scripts
uv add seaborn matplotlib pandas
```

### Execution Pipeline
```bash
# 1. Download raw Kaggle dataset and execute streaming validation to ./data/parsed_tomato.csv
uv run python main.py

# 2. Verify aggregation schemas on initial 90 rows (3 reconstructed battles)
uv run python tomato_parser.py

# 3. Execute concurrent Polars analytical queries and render distribution plots
uv run python data_exploration.py

# 4. Generate replays_data_agg_class_tier.csv via p_row_to_battle_agg_class_tier()
# (Ensure replays_data_agg_class_tier.csv is present in the working directory before training)

# 5. Train and evaluate per-map SVR and XGBoost baselines (exports to ./results/svr_xgb/)
uv run python pred_model.py

# 6. Train and evaluate per-map PyTorch DCN-v1 with Cauchy loss (requires ./results/ directory)
mkdir -p results
uv run python pred_model_V.py

# 7. Train and evaluate global PyTorch DCN-v1 with Huber loss and MedianPruner
uv run python pred_model_VI.py
```
