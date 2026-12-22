"""Local stdio MCP tools for classification with TabPFN."""

import csv
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from anyio import from_thread, to_thread
from mcp.server.fastmcp import Context, FastMCP
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

mcp = FastMCP("supervised-learning", log_level="WARNING")
prepared: dict[str, tuple[pd.DataFrame, dict]] = {}


def agent_path(name: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name):
        raise ValueError("Agent names use lowercase letters, digits and hyphens.")
    return Path(os.environ.get("SLA_HOME", Path.cwd() / ".supervised-learning")) / name


def read_csv(path: str) -> pd.DataFrame:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
            raise ValueError("The CSV needs unique, nonblank column names.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"CSV record ending on line {reader.line_num} has the wrong number of fields.")
            rows.append(row)
    if not rows:
        raise ValueError("The CSV contains no data rows.")
    return pd.DataFrame(rows, columns=header)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.apply(lambda column: column.astype("string").str.strip().replace("", pd.NA))


def typed_features(frame: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    frame = clean(frame)
    for name in numeric:
        values = pd.to_numeric(frame[name], errors="coerce")
        invalid = frame[name].notna() & (values.isna() | values.isin([np.inf, -np.inf]))
        if invalid.any():
            raise ValueError(f"Column {name!r} contains {int(invalid.sum())} invalid numeric values.")
        frame[name] = values.astype(float)
    return frame.astype({name: object for name in frame if name not in numeric}).replace({pd.NA: np.nan})


def split_rows(frame: pd.DataFrame, target: str, group: str | None):
    labels = frame[target]
    label_set = set(labels)
    if len(label_set) < 2 or labels.value_counts().min() < 2:
        raise ValueError("Training requires at least two classes with at least two rows per class.")
    if group is None:
        rng = np.random.default_rng(42)
        train_rows, test_rows = [], []
        for positions in labels.groupby(labels, sort=True).indices.values():
            positions = rng.permutation(positions)
            count = max(1, round(len(positions) * 0.2))
            test_rows.extend(positions[:count])
            train_rows.extend(positions[count:])
        return rng.permutation(train_rows), rng.permutation(test_rows)
    else:
        groups = frame[group]
        if groups.isna().any():
            raise ValueError(f"Group column {group!r} has missing values.")
        for folds in range(min(5, groups.nunique()), 1, -1):
            splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
            for train, test in splitter.split(frame, labels, groups):
                if set(labels.iloc[train]) == label_set and set(labels.iloc[test]) == label_set:
                    return train, test
    raise ValueError("Could not create a holdout split with every class in both sets. Supply more labeled rows.")


def score(actual, predicted, classes: list[str]) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=classes, zero_division=0
    )
    return {
        "rows": len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1.mean()),
        "by_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "labeled_rows": int(support[index]),
            }
            for index, label in enumerate(classes)
        },
    }


@contextmanager
def atomic_file(path: Path):
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    os.close(descriptor)
    staging = Path(temporary)
    try:
        yield staging
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    with atomic_file(path) as staging:
        staging.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_agent(name: str) -> tuple[Path, dict]:
    path = agent_path(name)
    metadata = path / "agent.json"
    if not metadata.is_file():
        raise ValueError(f"No trained agent named {name!r}. Run create first.")
    return path, json.loads(metadata.read_text(encoding="utf-8"))


@mcp.tool()
def prepare_training_csv(
    name: str,
    description: str,
    train_csv: str,
    target: str,
    group_column: str | None = None,
    model_path: str | None = None,
) -> dict[str, str]:
    """Validate a local training CSV and prepare the rows for a classifier."""
    if agent_path(name).exists():
        raise ValueError(f"Agent {name!r} already exists. Choose a new name.")
    if not description.strip():
        raise ValueError("Give the agent a description.")
    if model_path is not None and not Path(model_path).is_file():
        raise ValueError(f"The local model checkpoint does not exist: {model_path}")
    source = clean(read_csv(train_csv))
    if target not in source:
        raise ValueError(f"Target {target!r} is absent. Available columns: {', '.join(source.columns)}")
    if group_column is not None and (group_column == target or group_column not in source):
        raise ValueError("The group column must be an input column in the CSV.")
    predictors = [name for name in source if name not in {target, group_column}]
    if not predictors:
        raise ValueError("Supply at least one predictor column.")
    labeled = source.dropna(subset=[target])
    frame = labeled.drop_duplicates().reset_index(drop=True)
    ticket = uuid4().hex
    prepared[ticket] = (frame, {
        "name": name,
        "description": description,
        "target": target,
        "training_csv": str(Path(train_csv).resolve()),
        "group_column": group_column,
        "features": predictors,
        "cleanup": {
            "missing_label_rows_removed": len(source) - len(labeled),
            "exact_duplicate_rows_removed": len(labeled) - len(frame),
            "blank_feature_cells_retained": int(frame[predictors].isna().sum().sum()),
        },
        "model_path": model_path,
    })
    return {"ticket": ticket}


@mcp.tool()
async def train_classifier(ticket: str, ctx: Context) -> dict[str, Any]:
    """Evaluate a local TabPFN classifier and save its fitted state."""
    return await to_thread.run_sync(_train_classifier, ticket, ctx)


def _train_classifier(ticket: str, ctx: Context) -> dict[str, Any]:
    from_thread.run(ctx.report_progress, 15, 100, "Training CSV checked")
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import save_fitted_tabpfn_model

    if ticket not in prepared:
        raise ValueError("Prepare the training CSV first in the same MCP session.")
    frame, metadata = prepared.pop(ticket)
    target, features = metadata["target"], metadata["features"]
    train, test = split_rows(frame, target, metadata["group_column"])
    # Infer input types from training rows only.
    numerical = []
    for feature in features:
        values = frame[feature].iloc[train].dropna()
        converted = pd.to_numeric(values, errors="coerce")
        if len(values) and converted.notna().all() and np.isfinite(converted).all():
            numerical.append(feature)
    X = typed_features(frame[features], numerical)
    y = frame[target].astype(str)
    checkpoint = metadata.pop("model_path")
    options = {"device": "auto", "random_state": 42, "n_estimators": 4}
    if checkpoint:
        classifier = TabPFNClassifier(model_path=checkpoint, **options)
    else:
        classifier = TabPFNClassifier.create_default_for_version(ModelVersion.V2, **options)
    classifier.set_params(model_path=str(classifier.model_path))
    from_thread.run(ctx.report_progress, 35, 100, "Fitting TabPFN")
    classifier.fit(X.iloc[train], y.iloc[train])
    from_thread.run(ctx.report_progress, 60, 100, "Evaluating held-out rows")
    classes = [str(label) for label in classifier.classes_]
    evaluation = score(y.iloc[test], classifier.predict(X.iloc[test]), classes)
    evaluation["training_rows"] = len(train)
    metadata.update(numeric=numerical, classes=classes, evaluation=evaluation)
    destination = agent_path(metadata["name"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    fitted = destination / "classifier.tabpfn_fit"
    try:
        from_thread.run(ctx.report_progress, 85, 100, "Saving the fitted agent")
        save_fitted_tabpfn_model(classifier, fitted)
        # Publish the metadata after the model is ready so readers never load a partial fit.
        write_json(destination / "agent.json", metadata)
    except Exception:
        fitted.unlink(missing_ok=True)
        fitted.with_suffix(".zip").unlink(missing_ok=True)
        destination.rmdir()
        raise
    from_thread.run(ctx.report_progress, 100, 100, "Training complete")
    return {"name": metadata["name"], "target": target, "classes": classes,
            "cleanup": metadata["cleanup"], "held_out_evaluation": evaluation}


@mcp.tool()
async def predict(
    name: str, ctx: Context, csv: str | None = None, row_json: dict | None = None
) -> dict[str, Any]:
    """Predict one row or a local CSV with a saved classifier."""
    return await to_thread.run_sync(_predict, name, csv, row_json, ctx)


def _predict(name: str, csv: str | None, row_json: dict | None, ctx: Context) -> dict:
    if (csv is None) == (row_json is None):
        raise ValueError("Supply one CSV or one row.")
    path, metadata = load_agent(name)
    source = read_csv(csv) if csv is not None else pd.DataFrame([row_json])
    features = metadata["features"]
    missing = [column for column in features if column not in source]
    if missing:
        raise ValueError(f"Missing input columns: {', '.join(missing)}")
    classes = metadata["classes"]
    label_column = "predicted_" + metadata["target"]
    probability_columns = [f"probability_{label}" for label in classes]
    collisions = set(source) & {label_column, *probability_columns}
    if collisions:
        raise ValueError(f"Prediction columns already exist in the input: {', '.join(sorted(collisions))}")
    from_thread.run(ctx.report_progress, 20, 100, "Prediction input checked")
    from tabpfn.model_loading import load_fitted_tabpfn_model

    classifier = load_fitted_tabpfn_model(path / "classifier.tabpfn_fit", device="auto")
    from_thread.run(ctx.report_progress, 45, 100, "Scoring rows with TabPFN")
    probabilities = classifier.predict_proba(typed_features(source[features], metadata["numeric"]))
    labels = [classes[index] for index in probabilities.argmax(axis=1)]
    if csv is None:
        from_thread.run(ctx.report_progress, 100, 100, "Prediction complete")
        return {label_column: labels[0], "probabilities": dict(zip(classes, probabilities[0].tolist()))}
    input_path = Path(csv)
    output = input_path.with_name(f"{input_path.stem}_predictions.csv")
    scored = source.assign(**{label_column: labels})
    scored[probability_columns] = probabilities
    summary = {
        "output_csv": str(output),
        "rows_scored": len(scored),
        "predicted_counts": {label: labels.count(label) for label in classes},
    }
    target = metadata["target"]
    if target in source:
        truth = clean(source[[target]])[target]
        observed = truth.notna()
        unknown = sorted(set(truth[observed]) - set(classes))
        if unknown:
            raise ValueError(f"Unrecognized values in {target!r}: {', '.join(unknown)}")
        if observed.any():
            summary["batch_evaluation"] = score(
                truth[observed], np.asarray(labels)[observed.to_numpy()], classes
            )
    from_thread.run(ctx.report_progress, 85, 100, "Saving predictions")
    with atomic_file(output) as staging:
        scored.to_csv(staging, index=False, encoding="utf-8-sig")
    write_json(path / "latest-batch.json", summary)
    from_thread.run(ctx.report_progress, 100, 100, "Prediction complete")
    return summary


def evaluation_rows(evaluation: dict, prefix: str = ""):
    summary_names = {
        "rows": "Evaluation rows",
        "accuracy": "Accuracy",
        "macro_f1": "Macro F1",
        "training_rows": "Training rows",
    }
    for key, name in summary_names.items():
        if key in evaluation:
            yield f"{prefix}{name}", evaluation[key]
    class_names = {
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "labeled_rows": "Labeled rows",
    }
    for label, metrics in evaluation["by_class"].items():
        for key, name in class_names.items():
            yield f"{prefix}{name} ({label})", metrics[key]


@mcp.tool()
def get_metrics(name: str) -> dict[str, str]:
    """Write holdout metrics and the most recent batch summary to a CSV."""
    path, metadata = load_agent(name)
    latest = path / "latest-batch.json"
    rows = list(evaluation_rows(metadata["evaluation"]))
    if latest.is_file():
        batch = json.loads(latest.read_text(encoding="utf-8"))
        prediction = Path(batch["output_csv"])
        output = prediction.with_name(f"{prediction.stem}_metrics.csv")
        rows.append(("Rows scored", batch["rows_scored"]))
        for label, count in batch["predicted_counts"].items():
            rows.append((f"Predicted count ({label})", count))
        if "batch_evaluation" in batch:
            rows.extend(evaluation_rows(batch["batch_evaluation"], prefix="Batch "))
    else:
        training_csv = metadata.get("training_csv")
        output_folder = Path(training_csv).parent if training_csv else path
        output = output_folder / f"{name}_metrics.csv"
    with atomic_file(output) as staging:
        with staging.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("metric", "value"))
            writer.writerows(rows)
    return {"metrics_csv": str(output.resolve())}


if __name__ == "__main__":
    mcp.run(transport="stdio")
