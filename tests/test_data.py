import numpy as np
import pandas as pd
import pytest

from src.data import build_series, flag_outliers, load_raw


def make_cfg(raw_path, start="2017-01-05", end="2017-02-05"):
    return {
        "paths": {"raw_data": str(raw_path)},
        "data": {"date_col": "date", "target_col": "orders"},
        "series": {"start_date": start, "end_date": end},
    }


def make_raw(start="2017-01-01", periods=60, value=100):
    idx = pd.date_range(start, periods=periods, freq="D", name="date")
    return pd.Series(value, index=idx, name="orders", dtype="int64")


def write_csv(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# ---- load_raw ----
def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.extract"):
        load_raw(make_cfg(tmp_path / "nope.csv"))


def test_load_raw_missing_column(tmp_path):
    p = write_csv(tmp_path / "x.csv", "date,count\n2017-01-01,5\n")
    with pytest.raises(ValueError, match="Missing columns"):
        load_raw(make_cfg(p))


def test_load_raw_duplicate_dates(tmp_path):
    p = write_csv(tmp_path / "x.csv", "date,orders\n2017-01-01,5\n2017-01-01,6\n")
    with pytest.raises(ValueError, match="duplicate dates"):
        load_raw(make_cfg(p))


def test_load_raw_negative_orders(tmp_path):
    p = write_csv(tmp_path / "x.csv", "date,orders\n2017-01-01,-1\n")
    with pytest.raises(ValueError, match="negative"):
        load_raw(make_cfg(p))


def test_load_raw_bad_date(tmp_path):
    p = write_csv(tmp_path / "x.csv", "date,orders\nnot-a-date,5\n")
    with pytest.raises(ValueError, match="unparseable"):
        load_raw(make_cfg(p))


def test_load_raw_sorts_by_date(tmp_path):
    p = write_csv(tmp_path / "x.csv", "date,orders\n2017-01-02,7\n2017-01-01,5\n")
    s = load_raw(make_cfg(p))
    assert list(s.index) == sorted(s.index)
    assert s.iloc[0] == 5


# ---- build_series ----
def test_build_series_applies_cutoffs():
    out = build_series(make_raw(), make_cfg("unused"))
    assert out.index.min() == pd.Timestamp("2017-01-05")
    assert out.index.max() == pd.Timestamp("2017-02-05")
    assert len(out) == 32


def test_build_series_fills_gap_with_zero_and_flags_it():
    raw = make_raw().drop(pd.Timestamp("2017-01-10"))
    out = build_series(raw, make_cfg("unused"))
    assert out.loc["2017-01-10", "orders"] == 0
    assert bool(out.loc["2017-01-10", "is_filled"]) is True
    assert int(out["is_filled"].sum()) == 1
    assert out.index.is_monotonic_increasing
    assert len(out) == 32


def test_build_series_requires_cutoffs():
    with pytest.raises(ValueError, match="must be set"):
        build_series(make_raw(), make_cfg("unused", start=None))


def test_build_series_start_not_before_end():
    with pytest.raises(ValueError, match="before end_date"):
        build_series(make_raw(), make_cfg("unused", start="2017-02-01", end="2017-01-10"))


def test_build_series_cutoff_outside_extract():
    with pytest.raises(ValueError, match="outside the extract"):
        build_series(make_raw(), make_cfg("unused", start="2016-12-01"))


def test_build_series_does_not_change_values():
    rng = np.random.default_rng(0)
    raw = make_raw()
    raw[:] = 100 + rng.integers(-3, 4, size=len(raw))
    raw.iloc[20] = 1000
    out = build_series(raw, make_cfg("unused"))
    expected = raw.loc[out.index]
    assert (out["orders"].values == expected.values).all()


# ---- flag_outliers ----
def test_flag_outliers_catches_spike_and_leaves_values_alone():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2017-01-02", periods=120, freq="D")
    s = pd.Series(100 + rng.integers(-3, 4, size=120), index=idx)
    s.iloc[60] = 1000
    before = s.copy()
    flags = flag_outliers(s)
    assert bool(flags.iloc[60]) is True
    assert int(flags.sum()) <= 3
    assert s.equals(before)


def test_flag_outliers_constant_series_flags_nothing():
    idx = pd.date_range("2017-01-02", periods=60, freq="D")
    flags = flag_outliers(pd.Series(50, index=idx))
    assert int(flags.sum()) == 0