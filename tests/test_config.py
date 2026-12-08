import pandas as pd
import pytest
import yaml

from src.config import load_config


def test_duplicate_top_level_key_is_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("series:\n  start_date: a\nseries:\n  start_date: b\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_config(str(p))


def test_duplicate_nested_key_is_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("series:\n  start_date: a\n  start_date: b\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_config(str(p))


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "nope.yaml"))


def test_project_config_has_required_sections_and_valid_cutoffs():
    cfg = load_config()
    for key in ("paths", "database", "orders", "data", "series", "events", "forecast", "logging"):
        assert key in cfg, f"missing section {key}"
    start = pd.Timestamp(cfg["series"]["start_date"])
    end = pd.Timestamp(cfg["series"]["end_date"])
    assert start < end
    assert cfg["orders"]["excluded_statuses"]


def test_project_config_forecast_settings():
    f = load_config()["forecast"]
    for key in ("horizon_days", "n_folds", "step_days", "holdout_days", "min_train_days", "seasonal_period"):
        assert key in f, f"missing forecast.{key}"
        assert f[key] >= 1