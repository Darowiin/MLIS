#!/usr/bin/env python3
"""Train and evaluate the unsupervised IQR detector for lab variant 2."""

import argparse
import csv
import json
import math
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import RobustScaler, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_FEATURES = {"id", "split", "label", "attack_cat", "payload_preview"}
PREDICTION_COLUMNS = {"anomaly_score", "is_anomaly"}
MISSING_VALUES = {"", "na", "n/a", "nan", "none", "null", "<na>"}


class ConfigError(Exception):
    """Invalid configuration or command arguments."""


class DataError(Exception):
    """Invalid data, model or output path."""


def excluded_features(config):
    data = config["data"]
    excluded = {data["split_column"], data["label_column"], data["id_column"]}
    return FORBIDDEN_FEATURES | PREDICTION_COLUMNS | excluded | set(
        data["text_columns"] + data["exclude_columns"]
    )


def load_config(path):
    try:
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read configuration {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConfigError("configuration must be a YAML mapping")

    fields = {
        "data": {
            "train_path": str, "test_path": str, "split_column": str,
            "train_split": str, "test_split": str, "label_column": str,
            "id_column": str, "text_columns": list, "exclude_columns": list,
        },
        "features": {"include": list},
        "method": {"name": str, "params": dict},
        "preprocessing": {"missing": str, "transform": str, "scaling": str, "fit_on": str},
        "paths": {"models_dir": str, "plots_dir": str, "reports_dir": str, "artifacts_dir": str},
    }
    for name, keys in fields.items():
        section = config.get(name)
        if not isinstance(section, dict):
            raise ConfigError(f"{name} must be a mapping")
        for key, kind in keys.items():
            value = section.get(key)
            if not isinstance(value, kind):
                raise ConfigError(f"{name}.{key} must have type {kind.__name__}")
            if kind is str and not value.strip():
                raise ConfigError(f"{name}.{key} must be nonempty")
            if kind is list and any(not isinstance(item, str) or not item.strip() for item in value):
                raise ConfigError(f"{name}.{key} must contain only nonempty column names")

    method = config["method"]
    if type(config.get("variant")) is not int or config["variant"] != 2 or method["name"] != "iqr":
        raise ConfigError("this detector supports variant 2 (method.name=iqr)")
    params = method["params"]
    if set(params) != {"multiplier", "aggregation", "zero_iqr"}:
        raise ConfigError("method.params must contain multiplier, aggregation and zero_iqr")
    multiplier = params["multiplier"]
    if type(multiplier) not in (int, float) or not 0 < multiplier < math.inf:
        raise ConfigError("method.params.multiplier must be a finite positive number")
    if params["aggregation"] != "max" or params["zero_iqr"] != "drop":
        raise ConfigError("IQR requires aggregation=max and zero_iqr=drop")

    prep_options = {
        "missing": ("median", "zero"),
        "transform": ("none", "signed_log1p"),
        "scaling": ("none", "standard", "robust"),
        "fit_on": ("train",),
    }
    for key, options in prep_options.items():
        if config["preprocessing"][key] not in options:
            raise ConfigError(f"preprocessing.{key} must be one of {', '.join(options)}")
    if config["data"]["train_split"] == config["data"]["test_split"]:
        raise ConfigError("data.train_split and data.test_split must differ")
    features = config["features"]["include"]
    if len(features) != len(set(features)):
        raise ConfigError("features.include contains duplicates")
    forbidden = sorted(set(features) & excluded_features(config))
    if forbidden:
        raise ConfigError(f"features.include contains forbidden columns: {', '.join(forbidden)}")
    return config


def project_path(path):
    return ROOT / path


def read_csv(path):
    # Keep the original field values for export, including IDs, empty fields and text.
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream, strict=True), [])
            if not header or any(not name.strip() for name in header):
                raise DataError(f"missing or invalid CSV header in {path}")
            if len(set(header)) != len(header):
                raise DataError(f"duplicate column names in {path}")
            stream.seek(0)
            frame = pd.read_csv(stream, dtype=str, keep_default_na=False)
    except (OSError, UnicodeError, csv.Error, pd.errors.ParserError) as exc:
        raise DataError(f"cannot read CSV {path}: {exc}") from exc
    if not isinstance(frame.index, pd.RangeIndex) or frame.empty:
        raise DataError(f"CSV has an unexpected row format or no records: {path}")
    return frame


def select_split(frame, split_column, split, *, required=False):
    if split_column not in frame:
        if required:
            raise DataError(f"required split column is missing: {split_column}")
        return frame
    if split is None:
        return frame
    selected = frame.loc[frame[split_column] == split]
    if selected.empty:
        raise DataError(f"no records with {split_column}={split!r}")
    return selected


def numeric_column(series):
    # Mask missing tokens before conversion so malformed numbers can be diagnosed.
    missing = series.astype("string").str.strip().str.lower().isin(MISSING_VALUES) | series.isna()
    numbers = pd.to_numeric(series.mask(missing), errors="coerce").astype(float)
    invalid = (~missing & numbers.isna()) | np.isinf(numbers)
    return numbers, invalid


def numeric_features(frame, config):
    requested = config["features"]["include"]
    excluded = excluded_features(config)
    candidates = requested or [column for column in frame if column not in excluded]
    missing = [column for column in candidates if column not in frame]
    if missing:
        raise DataError(f"required feature columns are missing: {', '.join(missing)}")
    features = {}
    for column in candidates:
        numbers, invalid = numeric_column(frame[column])
        if invalid.any():
            if requested:
                raise DataError(f"feature {column!r} contains {invalid.sum()} invalid numeric values")
            continue
        if requested or numbers.notna().any():
            features[column] = numbers
    if not features:
        raise DataError("no usable numeric feature columns")
    return pd.DataFrame(features, index=frame.index)


def training_features(config):
    data = config["data"]
    frame = read_csv(project_path(data["train_path"]))
    train = select_split(frame, data["split_column"], data["train_split"], required=True)
    return numeric_features(train, config)


def describe_features(features):
    stats = pd.DataFrame({
        "missing": features.isna().sum(),
        "zero_variance": features.nunique() == 1,
        "min": features.min(),
        "max": features.max(),
        "mean": features.mean(),
        "std": features.std(ddof=0),
    })
    return {"trained_rows": len(features), "features": json.loads(stats.to_json(orient="index"))}


def prepare(features, preprocessor, *, fit=False):
    options = preprocessor["options"]
    prepared = features.fillna(preprocessor["fill_values"])
    if options["transform"] == "signed_log1p":
        prepared = np.sign(prepared) * np.log1p(np.abs(prepared))
    scaler = preprocessor["scaler"]
    if scaler is not None:
        values = scaler.fit_transform(prepared) if fit else scaler.transform(prepared)
        prepared = pd.DataFrame(values, index=features.index, columns=features.columns)
    return prepared


def fit_iqr(features, config):
    options = config["preprocessing"]
    params = config["method"]["params"]
    # Fully missing columns cannot yield a fence even under zero imputation.
    available = features.loc[:, features.notna().any()]
    if available.empty:
        raise DataError("all configured features are entirely missing on train")

    if options["missing"] == "median":
        fill_values = available.median()
    else:
        fill_values = pd.Series(0.0, index=available.columns)
    preprocessor = {
        "options": options,
        "fill_values": fill_values,
        "scaler": None,
    }
    prepared = prepare(available, preprocessor)
    q1, q3 = prepared.quantile([0.25, 0.75], interpolation="linear").to_numpy()
    iqr = q3 - q1
    valid = np.isfinite(iqr) & (iqr > 0)
    if not valid.any():
        raise DataError("no feature has a finite positive IQR on train")
    used = available.columns[valid].tolist()
    preprocessor["fill_values"] = fill_values.loc[used]
    q1, q3 = q1[valid], q3[valid]
    scalers = {"standard": StandardScaler, "robust": RobustScaler}
    if options["scaling"] in scalers:
        preprocessor["scaler"] = scalers[options["scaling"]]()
        prepared = prepare(available.loc[:, used], preprocessor, fit=True)
        q1, q3 = prepared.quantile([0.25, 0.75], interpolation="linear").to_numpy()
    return {
        "method": config["method"]["name"],
        "features": used,
        "params": params,
        "preprocessor": preprocessor,
        "estimator": None,
        "state": {
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "dropped_features": [name for name in features if name not in used],
        },
        "threshold": float(params["multiplier"]),
    }


def predict(frame, model):
    prep = model["preprocessor"]
    features = {}
    for column in prep["fill_values"].index:
        if column not in frame:
            raise DataError(f"required feature column is missing: {column}")
        numbers, invalid = numeric_column(frame[column])
        if invalid.any():
            raise DataError(f"feature {column!r} contains {invalid.sum()} invalid numeric values")
        features[column] = numbers
    prepared = prepare(pd.DataFrame(features, index=frame.index), prep)
    values = prepared.loc[:, model["features"]].to_numpy()
    state = model["state"]
    distance = np.maximum(state["q1"] - values, values - state["q3"])
    scores = np.maximum(distance / state["iqr"], 0).max(axis=1)
    if not np.isfinite(scores).all():
        raise DataError("could not calculate finite anomaly scores")
    return scores, (scores > model["threshold"]).astype("int8")


def predict_with_saved_model(frame, path, config):
    try:
        model = joblib.load(path)
        if not isinstance(model, dict) or model.get("method") != config["method"]["name"]:
            raise DataError(f"saved model does not match the configured method: {path}")
        fitted_columns = set(model["preprocessor"]["fill_values"].index)
        if fitted_columns & excluded_features(config):
            raise DataError(f"saved model contains forbidden features: {path}")
        return predict(frame, model)
    except (pickle.UnpicklingError, AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
        raise DataError(f"invalid saved model {path}: {exc}") from exc


def evaluate_predictions(frame, ground_truth):
    required = {ground_truth, *PREDICTION_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DataError(f"required evaluation columns are missing: {', '.join(missing)}")
    if ground_truth in PREDICTION_COLUMNS:
        raise ConfigError("--ground-truth must name an independent ground-truth column")
    truth = pd.to_numeric(frame[ground_truth], errors="coerce")
    decisions = pd.to_numeric(frame["is_anomaly"], errors="coerce")
    scores = pd.to_numeric(frame["anomaly_score"], errors="coerce")
    if not truth.isin([0, 1]).all() or not decisions.isin([0, 1]).all():
        raise DataError("ground truth and is_anomaly must contain only 0 or 1")
    if not np.isfinite(scores).all():
        raise DataError("anomaly_score must contain only finite numbers")
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, decisions, average="binary", zero_division=0
    )
    matrix = confusion_matrix(truth, decisions, labels=[0, 1])
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(truth, scores)) if truth.nunique() == 2 else None,
        "confusion_matrix": dict(zip(("tn", "fp", "fn", "tp"), matrix.ravel().tolist())),
        "n_samples": len(frame),
        "n_anomalies": int(decisions.sum()),
        "anomaly_rate": float(decisions.mean()),
    }


def json_text(document):
    return json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def run(args, config):
    command = args.command
    data = config["data"]
    paths = config["paths"]
    method = config["method"]["name"]
    identity = {
        "variant": config["variant"],
        "method": method,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if command == "stats":
        return describe_features(training_features(config))
    if command == "train":
        features = training_features(config)
        model = fit_iqr(features, config)
        model_dir = args.model_dir or project_path(paths["models_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            **identity,
            "features": model["features"],
            "preprocessing": config["preprocessing"],
            "params": model["params"],
            "threshold": model["threshold"],
            "trained_rows": len(features),
            "dropped_features": model["state"]["dropped_features"],
        }
        joblib.dump(model, model_dir / "model.joblib")
        (model_dir / "model_meta.json").write_text(json_text(metadata), encoding="utf-8")
        return metadata

    split = None if args.split == "all" else (args.split or data["test_split"])
    source = args.input if command == "detect" else args.predictions
    frame = select_split(read_csv(source), data["split_column"], split)
    if command == "detect":
        conflicts = sorted(PREDICTION_COLUMNS & set(frame.columns))
        if conflicts:
            raise DataError(f"input already contains prediction columns: {', '.join(conflicts)}")
        model_dir = args.model_dir or project_path(paths["models_dir"])
        scores, decisions = predict_with_saved_model(frame, model_dir / "model.joblib", config)
        output = frame.assign(anomaly_score=scores, is_anomaly=decisions)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(args.output, index=False, encoding="utf-8")
        return {"n_samples": len(frame), "n_anomalies": int(decisions.sum()), "output": str(args.output)}

    metrics = evaluate_predictions(frame, args.ground_truth or data["label_column"])
    metrics.update(identity)
    reports_dir = project_path(paths["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json_text(metrics), encoding="utf-8")
    matrix = metrics["confusion_matrix"]
    report = (
        "# Confusion matrix (IQR)\n\n"
        "| Actual / Predicted | 0 (normal) | 1 (anomaly) |\n"
        "|---|---:|---:|\n"
        f"| 0 (normal) | TN = {matrix['tn']} | FP = {matrix['fp']} |\n"
        f"| 1 (attack) | FN = {matrix['fn']} | TP = {matrix['tp']} |\n"
    )
    (reports_dir / "confusion_matrix.md").write_text(report, encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stats", "train", "detect", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=ROOT / "config" / "config.yaml")
        if name in {"train", "detect"}:
            command.add_argument("--model-dir", type=Path)
        if name in {"detect", "evaluate"}:
            command.add_argument("--split", help="split to select (default: configured test split); all disables filtering")
        if name == "detect":
            command.add_argument("--input", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--predictions", type=Path, required=True)
            command.add_argument("--ground-truth", help="binary truth column (default: configured label column)")
    try:
        args = parser.parse_args()
        print(json_text(run(args, load_config(args.config))), end="")
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except (DataError, OSError, EOFError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
