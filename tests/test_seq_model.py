import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.seq_model import (
    NAME,
    NBeatsMLP,
    fit,
    load_checkpoint,
    make_windows,
    min_train_days,
    predict,
    replace_model,
    save_checkpoint,
)

PARAMS = {"input_days": 14, "val_days": 7, "hidden": 8, "blocks": 2, "dropout": 0.1, "lr": 0.01,
          "weight_decay": 0.0, "batch_size": 16, "max_epochs": 5, "patience": 3}
CPU = torch.device("cpu")


def series(n=80):
    return 100 + 20 * np.sin(np.arange(n) * 2 * np.pi / 7)


def test_window_shapes_and_alignment():
    x, y = make_windows(np.arange(20.0), 5, 3)
    assert x.shape == (13, 5) and y.shape == (13, 3)
    assert x[0].tolist() == [0, 1, 2, 3, 4] and y[0].tolist() == [5, 6, 7]
    assert y[-1].tolist() == [17, 18, 19]


def test_window_bad_inputs():
    with pytest.raises(ValueError, match="too few"):
        make_windows(np.arange(5.0), 5, 1)
    with pytest.raises(ValueError, match="finite"):
        make_windows(np.array([1.0, np.nan, 2.0]), 1, 1)


def test_forward_shape():
    model = NBeatsMLP(14, 7, 8, 2, 0.0)
    assert model(torch.zeros(3, 14)).shape == (3, 7)


def test_same_seed_same_forecast_and_no_negative_values():
    a = predict(fit(series(), 7, PARAMS, 1, CPU), series(), CPU)
    b = predict(fit(series(), 7, PARAMS, 1, CPU), series(), CPU)
    assert a.shape == (7,) and (a >= 0).all()
    np.testing.assert_allclose(a, b)


def test_scaling_uses_only_the_fit_part():
    base = series()
    changed = base.copy()
    changed[-PARAMS["val_days"]:] *= 50
    assert fit(base, 7, PARAMS, 1, CPU)["scale"] == pytest.approx(fit(changed, 7, PARAMS, 1, CPU)["scale"])


def test_forecast_depends_only_on_the_last_input_days():
    ck = fit(series(), 7, PARAMS, 1, CPU)
    other = series()
    other[:-PARAMS["input_days"]] = 5.0
    np.testing.assert_allclose(predict(ck, series(), CPU), predict(ck, other, CPU))


def test_save_load_roundtrip(tmp_path):
    ck = fit(series(), 7, PARAMS, 1, CPU)
    save_checkpoint(ck, tmp_path / "m.pt")
    np.testing.assert_allclose(predict(load_checkpoint(tmp_path / "m.pt"), series(), CPU), predict(ck, series(), CPU))
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")


@pytest.mark.parametrize("values", [np.full(80, 5.0), -series(), np.append(series(), np.nan), series(20)])
def test_fit_rejects_bad_data(values):
    with pytest.raises(ValueError):
        fit(values, 7, PARAMS, 1, CPU)


def test_predict_needs_enough_history():
    with pytest.raises(ValueError, match="needs"):
        predict(fit(series(), 7, PARAMS, 1, CPU), series(10), CPU)


def test_min_train_days():
    assert min_train_days(PARAMS, 7) == 28


def test_replace_model_is_idempotent(tmp_path):
    path = tmp_path / "c.csv"
    pd.DataFrame({"model": ["naive"], "v": [1]}).to_csv(path, index=False)
    new = pd.DataFrame({"model": [NAME], "v": [2]})
    replace_model(path, new)
    replace_model(path, new)
    assert pd.read_csv(path)["model"].tolist() == ["naive", NAME]
