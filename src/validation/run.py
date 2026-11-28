import html
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.ingest import load_data
from src.models.train import (engineer_features, evaluate, split_data,
                              train_models)
from src.validation.checks import (MIN_ROWS, PSI_LIMIT, THRESHOLDS,
                                   check_data_integrity, check_drift,
                                   check_performance)

REPORT_PATH = Path("reports/validation_report.html")
FEATURE_COLS = ["user_mean", "user_count", "movie_mean", "movie_count"]


def evaluate_gate(ratings, movies, min_rows=MIN_ROWS, thresholds=THRESHOLDS):
    result = {"failures": [], "integrity": [], "time_drift": None,
              "feature_drift": None, "metrics": None}

    problems = check_data_integrity(ratings, movies, min_rows)
    result["integrity"] = problems
    if problems:
        result["failures"] = [f"integrity: {p}" for p in problems]
        return result

    ordered = ratings.sort_values("timestamp")
    cut = int(len(ordered) * 0.8)
    result["time_drift"] = check_drift(ordered.iloc[:cut], ordered.iloc[cut:],
                                       ["rating"])

    train, test = split_data(ratings)
    encoder, X_train = engineer_features(train, movies)
    models = train_models(encoder, X_train, train, movies)
    metrics = evaluate(models, test)
    result["metrics"] = metrics
    result["feature_drift"] = check_drift(X_train, encoder.transform(test),
                                          FEATURE_COLS)

    failures = [f"performance: {m}" for m in check_performance(metrics, thresholds)]
    for table in (result["time_drift"], result["feature_drift"]):
        for row in table[table["drifted"]].itertuples():
            failures.append(f"drift: {row.column} PSI={row.psi:.3f} > {PSI_LIMIT}")
    result["failures"] = failures
    return result


def render_report(result) -> str:
    failures = result["failures"]
    status = "PASSED" if not failures else "FAILED"
    color = "#1a7f37" if not failures else "#cf222e"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    parts = [f"<h1 style='color:{color}'>Validation gate: {status}</h1>",
             f"<p>Generated {now}</p>"]

    if failures:
        items = "".join(f"<li>{html.escape(f)}</li>" for f in failures)
        parts.append(f"<h2>Failures</h2><ul>{items}</ul>")

    parts.append("<h2>Data integrity</h2>")
    if result["integrity"]:
        items = "".join(f"<li>{html.escape(p)}</li>" for p in result["integrity"])
        parts.append(f"<ul>{items}</ul>")
    else:
        parts.append("<p>No problems found.</p>")

    for title, key in [("Drift: rating, oldest 80% vs newest 20%", "time_drift"),
                       ("Drift: model features, train vs test", "feature_drift")]:
        table = result[key]
        if table is not None:
            parts.append(f"<h2>{title}</h2>{table.round(4).to_html(index=False)}")

    if result["metrics"] is not None:
        metrics = pd.DataFrame(list(result["metrics"].items()),
                               columns=["metric", "value"])
        parts.append(f"<h2>Model metrics (test set)</h2>"
                     f"{metrics.round(4).to_html(index=False)}")

    body = "\n".join(parts)
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Validation report</title><style>"
            "body{font-family:sans-serif;margin:2rem}"
            "table{border-collapse:collapse}"
            "td,th{border:1px solid #ccc;padding:4px 10px}"
            f"</style></head><body>{body}</body></html>")


def main() -> int:
    ratings, movies, _ = load_data()
    result = evaluate_gate(ratings, movies)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_report(result), encoding="utf-8")

    for title, key in [("Rating drift (old vs new)", "time_drift"),
                       ("Feature drift (train vs test)", "feature_drift")]:
        if result[key] is not None:
            print(f"\n{title}")
            print(result[key].round(4).to_string(index=False))
    if result["metrics"] is not None:
        print("\nMetrics:", {k: round(v, 4) for k, v in result["metrics"].items()})

    if result["failures"]:
        print("\nVALIDATION GATE FAILED:")
        for failure in result["failures"]:
            print(" -", failure)
        return 1
    print(f"\nVALIDATION GATE PASSED (report: {REPORT_PATH})")
    return 0


if __name__ == "__main__":
    sys.exit(main())