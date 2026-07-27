# ============================================================
# tests/test_app_teja.py
# ============================================================
# WHY: Smoke test my copy of the example module, following the
# same pattern as tests/test_app_case.py.
#
# Run:
#   uv run python -m pytest

from mlstudio import app_teja


def test_app_teja_has_main() -> None:
    """Verify my module exposes a main function."""
    assert callable(app_teja.main)


def test_train_model_reports_rmse() -> None:
    """Verify my RMSE modification runs and returns a fitted model."""
    df = app_teja.load_data()
    df_clean = app_teja.make_clean_view(df)

    model = app_teja.train_model(df_clean)

    # A fitted LinearRegression has one coefficient per feature.
    assert len(model.coef_) == len(app_teja.FEATURE_COLS)
