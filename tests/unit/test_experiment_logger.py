from __future__ import annotations

import csv
import json

from ssal.experiments import ExperimentLogger


def test_logger_records_round_metrics(tmp_path) -> None:
    """Test that round metrics are recorded."""
    logger = ExperimentLogger(tmp_path)

    logger.log_round(
        round_index=1,
        metrics={
            "train_loss": 0.25,
            "train_accuracy": 0.91,
            "test_loss": 1.07,
            "test_accuracy": 0.73,
        },
        labeled_samples=5000,
        unlabeled_samples=45000,
    )

    assert len(logger.history) == 1
    assert logger.history[0]["round"] == 1
    assert logger.history[0]["labeled_samples"] == 5000
    assert logger.history[0]["test_accuracy"] == 0.73


def test_logger_saves_csv(tmp_path) -> None:
    """Test that metrics are persisted as CSV."""
    logger = ExperimentLogger(tmp_path)

    logger.log_round(
        round_index=1,
        metrics={
            "train_loss": 0.25,
            "train_accuracy": 0.91,
            "test_loss": 1.07,
            "test_accuracy": 0.73,
        },
        labeled_samples=5000,
        unlabeled_samples=45000,
    )

    path = logger.save_csv()

    assert path.exists()

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["round"] == "1"
    assert rows[0]["labeled_samples"] == "5000"


def test_logger_saves_history(tmp_path) -> None:
    """Test that complete history is persisted as JSON."""
    logger = ExperimentLogger(tmp_path)

    logger.log_round(
        round_index=1,
        metrics={
            "train_loss": 0.25,
            "train_accuracy": 0.91,
            "test_loss": 1.07,
            "test_accuracy": 0.73,
        },
        labeled_samples=5000,
        unlabeled_samples=45000,
    )

    path = logger.save_history()

    assert path.exists()

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        history = json.load(file)

    assert len(history["rounds"]) == 1
    assert history["rounds"][0]["round"] == 1
    assert history["rounds"][0]["test_accuracy"] == 0.73


def test_logger_saves_query_history_and_extended_metrics(tmp_path) -> None:
    logger = ExperimentLogger(tmp_path)
    logger.log_round(
        round_index=1,
        metrics={
            "test_macro_f1": 0.7,
            "test_balanced_accuracy": 0.71,
            "round_runtime_seconds": 2.0,
            "acquisition_query_runtime_seconds": 0.5,
        },
        labeled_samples=500,
        unlabeled_samples=49_500,
    )
    logger.log_query(
        1,
        [4, 9, 12],
        labeled_before=500,
        unlabeled_before=49_500,
        labeled_after=600,
        unlabeled_after=49_400,
    )
    logger.save()

    with (tmp_path / "queries.json").open(encoding="utf-8") as file:
        query_history = json.load(file)

    assert query_history["queries"][0]["indices"] == [4, 9, 12]
    assert query_history["queries"][0]["labeled_after"] == 600
    assert logger.history[0]["test_macro_f1"] == 0.7
