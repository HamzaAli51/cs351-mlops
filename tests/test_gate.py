import pandas as pd

from src.validation.run import evaluate_gate, render_report


def test_gate_stops_on_bad_data(ratings, movies):
    bad = pd.concat([ratings, ratings.iloc[[0]]], ignore_index=True)
    result = evaluate_gate(bad, movies, min_rows=100)
    assert any("duplicate" in f for f in result["failures"])
    assert result["metrics"] is None


def test_gate_fails_on_impossible_threshold(ratings, movies):
    strict = {"reg_rmse_max": 0.0, "clf_roc_auc_min": 0.0, "svd_rmse_max": 5.0}
    result = evaluate_gate(ratings, movies, min_rows=100, thresholds=strict)
    assert any("regression RMSE" in f for f in result["failures"])
    assert result["metrics"] is not None


def test_report_marks_failure(ratings, movies):
    bad = pd.concat([ratings, ratings.iloc[[0]]], ignore_index=True)
    report = render_report(evaluate_gate(bad, movies, min_rows=100))
    assert "FAILED" in report