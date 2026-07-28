# ============================================================
# tests/test_app_mpg_teja.py
# ============================================================
# WHY: Smoke test my Phase 5 custom project, following the same
# pattern as tests/test_app_case.py.
#
# Run:
#   uv run python -m pytest

from mlstudio import app_mpg_teja


def test_app_mpg_teja_has_main() -> None:
    """Verify my module exposes a main function."""
    assert callable(app_mpg_teja.main)


def test_clean_view_has_no_missing() -> None:
    """The clean view should have no missing values and only model columns."""
    df = app_mpg_teja.load_data()
    df_clean = app_mpg_teja.make_clean_view(df)

    assert df_clean.isna().sum().sum() == 0
    assert list(df_clean.columns) == app_mpg_teja.FEATURE_COLS + [
        app_mpg_teja.TARGET_COL
    ]


def test_train_models_compares_two_and_picks_one() -> None:
    """Both models should be trained and a valid winner chosen."""
    df = app_mpg_teja.load_data()
    df_clean = app_mpg_teja.make_clean_view(df)

    results, best_name, _y_test = app_mpg_teja.train_models(df_clean)

    assert set(results) == {"LinearRegression", "RandomForest"}
    assert best_name in results
    # A reasonable model should explain most of the variance in MPG.
    assert results[best_name].r2 > 0.7
