# Datasets

This directory documents the collision-avoidance dataset used to train the
machine-learning risk classifier in `backend/ml/`.

## ESA Collision Avoidance Challenge

The project uses the **ESA Advanced Concepts Team / Space Debris Office
Collision Avoidance Challenge** dataset.

- Source: https://kelvins.esa.int/collision-avoidance-challenge/data/
- License / usage: publicly released by ESA for ML research and challenge
  participation. It is explicitly suitable for academic and research use.
- Format: CDM-based (Conjunction Data Message) event records with a target
  variable `risk` = log10(Pc) (logarithm of the collision probability).

This is a genuinely appropriate dataset for this project because it contains
real conjunction-event features (miss distance, relative speed, covariance
sigma values, time to TCA, orbital state) and a scientifically defined
collision-risk target — exactly what a conjunction-risk prioritisation model
needs.

## Stored vs. downloaded

We do **not** commit the large raw CSV into the repository.

- The raw ESA training CSV is downloaded by `backend/ml/prepare_dataset.py`
  into a local directory (default `backend/ml/raw/`).
- The **preprocessed** train/validation splits are written to
  `backend/ml/processed/` as `train.csv` and `valid.csv`.
- The `backend/ml/processed/` files are the actual inputs to training.

> Note: The raw dataset is ~100 MB+. Keep it out of version control. The
> `.gitignore` already excludes `backend/ml/raw/` and processed artifacts.

## Feature schema

The single source of truth is `backend/ml/FEATURE_SCHEMA.py`. It is shared by
both the training pipeline and the production inference pipeline to guarantee
no training/inference feature mismatch.

| ESA column          | Production feature    | Unit      | Production source                          |
|---------------------|-----------------------|-----------|--------------------------------------------|
| `miss_distance`     | `miss_distance_m`     | meters    | conjunction `miss_distance_m`              |
| `relative_speed`    | `relative_velocity_km_s` | km/s   | conjunction `relative_velocity_km_s`       |
| `t_sigma_r`         | `sigma_radial_m`      | meters    | covariance `radial_m`                      |
| `t_sigma_t`         | `sigma_intrack_m`     | meters    | covariance `intrack_m`                     |
| `t_sigma_n`         | `sigma_crosstrack_m`  | meters    | covariance `crosstrack_m`                  |
| `t_j2k_sma`         | `semi_major_axis_km`  | km        | primary altitude + Earth radius            |
| `t_j2k_inc`         | `inclination_deg`     | degrees   | primary `inclination_deg`                  |
| `time_to_tca`       | `time_to_tca_hours`   | hours     | event `tca` − now                          |

## Target

The dataset provides `risk` = log10(Pc). We map it to a 3-class
risk-prioritisation target using the project's existing physics Pc thresholds:

- **High**   : Pc ≥ 1e-4  (operator action / High + Critical)
- **Medium** : 1e-6 ≤ Pc < 1e-4
- **Low**    : Pc < 1e-6    (Safe + Low / routine monitoring)

## Leakage prevention

Identifier and future-information columns are excluded from features:

```
event_id, mission_id, risk, max_risk_estimate, max_risk_scaling
```

The train/validation split is performed **by `event_id`** (grouped),
so rows from the same conjunction event never leak across the split.

## Reproducing

```powershell
cd backend
.\.venv\Scripts\python.exe ml\prepare_dataset.py
.\.venv\Scripts\python.exe ml\train_model.py
.\.venv\Scripts\python.exe ml\evaluate_model.py
```

See `backend/ml/README.md` (or the main project README) for the full pipeline.
</content>
