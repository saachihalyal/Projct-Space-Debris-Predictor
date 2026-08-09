"""
Dataset preparation for the SSA conjunction-risk ML layer.

Downloads (if not present) the public ESA Advanced Concepts Team / Space Debris
Office Collision Avoidance Challenge training dataset, validates it, extracts the
chosen features + target, and performs an event-grouped split so that CDM rows
from the same close encounter never span train/validation/test.

This is an OFFLINE/DEVELOPMENT operation. It is NOT invoked at server startup.

Dataset source (ESA Kelvins):
  https://kelvins.esa.int/collision-avoidance-challenge/data/
  train_data.zip -> train_data.csv ; test_data.csv

Outputs (written under backend/ml/processed/):
  train.csv   : row-level training samples (event-group split)
  valid.csv   : row-level validation samples
  splits.json : split + schema metadata
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import urllib.request
import zipfile

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from FEATURE_SCHEMA import (
    CLASS_ORDER,
    class_thresholds,
    esa_columns,
    feature_names,
    LEAKAGE_COLUMNS,
)

BASE_URL = "https://kelvins.esa.int/media/public/competitions/collision-avoidance-challenge"
TRAIN_URL = f"{BASE_URL}/train_data.zip"

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DOWNLOAD_DIR = os.path.join(HERE, "d")
DEFAULT_PROCESSED_DIR = os.path.join(HERE, "processed")

SEED = 42


def ensure_downloaded(download_dir: str) -> str:
    """Download and extract the ESA training CSV if not already present."""
    os.makedirs(download_dir, exist_ok=True)
    zip_path = os.path.join(download_dir, "train_data.zip")
    csv_path = os.path.join(download_dir, "train_data.csv")

    if not os.path.exists(csv_path):
        if not os.path.exists(zip_path):
            print(f"[prepare] Downloading training data from {TRAIN_URL} ...")
            urllib.request.urlretrieve(TRAIN_URL, zip_path)
        print(f"[prepare] Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(download_dir)

    if not os.path.exists(csv_path):
        raise RuntimeError("train_data.csv not found after download/extract.")
    return csv_path


def pc_to_class(pc: float) -> str:
    """Map a collision probability to the 3-class prioritization target."""
    if pc >= class_thresholds["High"]:
        return "High"
    if pc >= class_thresholds["Medium"]:
        return "Medium"
    return "Low"


def _to_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return math.nan


def build_dataset(csv_path: str) -> tuple[list[dict], list[str]]:
    """Read the ESA CSV and produce cleaned feature rows + target."""
    rows: list[dict] = []
    feature_cols = esa_columns()
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            try:
                risk = _to_float(raw.get("risk"))
                if math.isnan(risk):
                    continue
                pc = 10.0 ** risk
                label = pc_to_class(pc)
                event_id = raw.get("event_id")
                if event_id is None:
                    continue
                record = {"event_id": event_id, "label": label}
                for col in feature_cols:
                    record[col] = _to_float(raw.get(col))
                rows.append(record)
            except Exception:
                continue
    return rows, feature_cols


def write_csv(path: str, rows: list[dict], feature_cols: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["event_id", "label"] + feature_cols)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ESA conjunction dataset for ML training.")
    parser.add_argument("--download-dir", default=DEFAULT_DOWNLOAD_DIR)
    parser.add_argument("--processed-dir", default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--skip-download", action="store_true", help="Use existing train_data.csv if present.")
    args = parser.parse_args()

    if args.skip_download and os.path.exists(os.path.join(args.download_dir, "train_data.csv")):
        csv_path = os.path.join(args.download_dir, "train_data.csv")
        print(f"[prepare] Using existing CSV at {csv_path}")
    else:
        csv_path = ensure_downloaded(args.download_dir)

    rows, feature_cols = build_dataset(csv_path)
    print(f"[prepare] Loaded {len(rows):,} rows.")

    # Event-grouped split: no event_id may appear in both train and valid.
    event_ids = sorted({row["event_id"] for row in rows})
    events_arr = np.array(event_ids)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, valid_idx = next(gss.split(events_arr, groups=events_arr))
    train_events = {events_arr[i] for i in train_idx}
    valid_events = {events_arr[i] for i in valid_idx}

    # Sanity: no overlap
    overlap = train_events & valid_events
    if overlap:
        raise RuntimeError(f"Event overlap between train and valid: {len(overlap)} events.")

    train_rows = [row for row in rows if row["event_id"] in train_events]
    valid_rows = [row for row in rows if row["event_id"] in valid_events]

    os.makedirs(args.processed_dir, exist_ok=True)
    train_path = os.path.join(args.processed_dir, "train.csv")
    valid_path = os.path.join(args.processed_dir, "valid.csv")
    write_csv(train_path, train_rows, feature_cols)
    write_csv(valid_path, valid_rows, feature_cols)

    splits = {
        "seed": SEED,
        "split_method": "GroupShuffleSplit on event_id",
        "n_events": len(event_ids),
        "n_samples": len(rows),
        "n_train_samples": len(train_rows),
        "n_valid_samples": len(valid_rows),
        "n_train_events": len(train_events),
        "n_valid_events": len(valid_events),
        "features": feature_names(),
        "target": "label (3-class: Low/Medium/High from ESA log10 Pc)",
        "class_thresholds": class_thresholds,
        "leakage_columns_excluded": LEAKAGE_COLUMNS,
        "source_url": TRAIN_URL,
    }
    with open(os.path.join(args.processed_dir, "splits.json"), "w") as f:
        json.dump(splits, f, indent=2)

    print(f"[prepare] Train rows: {len(train_rows):,} ({len(train_events):,} events)")
    print(f"[prepare] Valid rows: {len(valid_rows):,} ({len(valid_events):,} events)")
    print(f"[prepare] Wrote train.csv, valid.csv, splits.json to {args.processed_dir}")
    print("[prepare] Done.")


if __name__ == "__main__":
    main()
