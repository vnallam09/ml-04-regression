"""app_mpg_teja.py - my custom Phase 5 regression project.

Predict a car's fuel efficiency (miles per gallon) from its specifications,
and compare two regression models to choose the better one.

Author: Venkat Teja Nallamothu
Date: 2026-07

Process:
    - Load the cars dataset.
    - Clean it (some horsepower values are missing).
    - Train and compare two models: LinearRegression and RandomForestRegressor.
    - Evaluate both with MAE, RMSE, and R-squared, then choose the better one.
    - Predict the MPG of one new car with the winning model.
    - Save charts for the project documentation.

Data Source:
- data/raw/mpg_teja.csv
  (the classic "auto MPG" dataset, saved from seaborn.load_dataset("mpg"))

Terminal command to run this file from the root project folder:

uv run python -m mlstudio.app_mpg_teja
"""

# === Section 1a. IMPORTS ===

from dataclasses import dataclass
import logging
from typing import Final

from datafun_toolkit.logger import get_logger, log_header
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split


# A trained model plus its scores on the test set.
@dataclass
class ModelResult:
    """Holds one trained model and how well it scored on the test set."""

    model: LinearRegression | RandomForestRegressor
    y_pred: NDArray[np.float64]
    mae: float
    rmse: float
    r2: float


# === Section 1b. LOGGER ===

LOG: logging.Logger = get_logger("ML", level="DEBUG")
log_header(LOG, "ML")

# === Section 1c. Configuration ===

DATASET_NAME: Final[str] = "mpg_teja"

# Predict miles per gallon (a continuous number) -> this is a regression task.
TARGET_COL: Final[str] = "mpg"

# Numeric car specifications used to predict MPG.
# I dropped "origin" (a category) and "name" (free text) to keep the model simple.
FEATURE_COLS: Final[list[str]] = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
]

TEST_SIZE: Final[float] = 0.25
RANDOM_STATE: Final[int] = 42

# Where to save charts for the project documentation.
IMAGE_DIR: Final[str] = "docs/images"

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 120)


# === Section 2. Load the Data ===


def load_data() -> pd.DataFrame:
    """Load the cars dataset from the data/raw folder."""
    LOG.info(f"Loading dataset: {DATASET_NAME}")

    df: pd.DataFrame = pd.read_csv(f"data/raw/{DATASET_NAME}.csv")

    LOG.info(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    LOG.debug(f"\n{df.head()}")

    return df


# === Section 3. Inspect ===


def inspect_basic(df: pd.DataFrame) -> None:
    """Inspect basic dataset structure."""
    LOG.info("Column names")
    LOG.debug(f"{list(df.columns)}")

    LOG.info("DataFrame info")
    df.info()

    LOG.info(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")


# === Section 4. Check Data Quality ===


def check_quality(df: pd.DataFrame) -> None:
    """Check missing values and duplicate rows."""
    LOG.info("Missing values by column")
    LOG.debug(f"\n{df.isna().sum()}")

    missing_hp: int = int(df["horsepower"].isna().to_numpy().sum())
    LOG.info(f"Rows missing horsepower: {missing_hp}")

    duplicate_count: int = df.duplicated().sum()
    LOG.info(f"Duplicate row count: {duplicate_count}")


# === Section 5. Create a Clean View ===


def make_clean_view(df: pd.DataFrame) -> pd.DataFrame:
    """Create a cleaned view for modeling.

    Keep only the numeric feature columns plus the target, then drop the
    few rows that are missing a horsepower reading.
    """
    LOG.info("Creating clean modeling view")

    selected_cols: list[str] = FEATURE_COLS + [TARGET_COL]
    df_selected: pd.DataFrame = df[selected_cols]  # type: ignore[assignment]

    df_no_missing: pd.DataFrame = df_selected.dropna()
    df_clean: pd.DataFrame = df_no_missing.copy()

    dropped: int = df_selected.shape[0] - df_clean.shape[0]
    LOG.info(f"Dropped {dropped} rows with missing values")
    LOG.info(f"Clean view: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
    return df_clean


# === Section 6. Train and Compare Two Models ===


def train_models(
    df_clean: pd.DataFrame,
) -> tuple[dict[str, ModelResult], str, pd.Series]:
    """Train LinearRegression and RandomForestRegressor and compare them.

    Returns a results dict keyed by model name, the name of the best model
    (highest R-squared on the test set), and the held-out test targets.
    """
    LOG.info("Splitting data into train and test sets")

    x = df_clean[FEATURE_COLS]
    y = df_clean[TARGET_COL]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    models: dict[str, LinearRegression | RandomForestRegressor] = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
        ),
    }

    results: dict[str, ModelResult] = {}

    for name, model in models.items():
        LOG.info(f"Training model: {name}")
        model.fit(x_train, y_train)
        y_pred: NDArray[np.float64] = model.predict(x_test)

        mae: float = mean_absolute_error(y_test, y_pred)
        rmse: float = root_mean_squared_error(y_test, y_pred)
        r2: float = r2_score(y_test, y_pred)

        LOG.info(f"{name}: MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.3f}")

        results[name] = ModelResult(
            model=model,
            y_pred=y_pred,
            mae=mae,
            rmse=rmse,
            r2=r2,
        )

    # Choose the model with the highest R-squared on the held-out test set.
    best_name: str = max(results, key=lambda n: results[n].r2)
    best_r2: float = results[best_name].r2
    LOG.info("========================")
    LOG.info(f"Best model: {best_name} (R2={best_r2:.3f})")
    LOG.info("========================")

    return results, best_name, pd.Series(y_test)


# === Section 7. Predict One New Case ===


def predict_example(model: LinearRegression | RandomForestRegressor) -> None:
    """Predict the MPG of one new car with the winning model."""
    LOG.info("Predicting one new car")

    # A midsize 4-cylinder car from 1980.
    new_car = pd.DataFrame(
        [
            {
                "cylinders": 4,
                "displacement": 120.0,
                "horsepower": 90.0,
                "weight": 2500,
                "acceleration": 16.0,
                "model_year": 80,
            }
        ]
    )

    predicted_mpg: float = float(model.predict(new_car)[0])

    LOG.info(f"New car:\n{new_car}")
    LOG.info(f"Predicted MPG: {predicted_mpg:.1f}")


# === Section 8. Visualizations ===


def make_plots(
    results: dict[str, ModelResult],
    best_name: str,
    y_test: pd.Series,
) -> None:
    """Save two charts: predicted-vs-actual for the best model, and its drivers."""
    best = results[best_name]
    y_pred = best.y_pred

    # Chart 1: predicted vs actual MPG for the winning model.
    LOG.info("Creating chart: predicted vs actual MPG")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=y_pred, ax=ax)
    low = float(min(y_test.min(), y_pred.min()))
    high = float(max(y_test.max(), y_pred.max()))
    ax.plot([low, high], [low, high], "--", color="gray", label="perfect prediction")
    ax.set_title(f"{best_name}: Predicted vs Actual MPG")
    ax.set_xlabel("Actual MPG")
    ax.set_ylabel("Predicted MPG")
    ax.legend()
    fig.tight_layout()
    path1 = f"{IMAGE_DIR}/mpg_pred_vs_actual_teja.png"
    fig.savefig(path1, dpi=100)
    LOG.info(f"Saved chart: {path1}")

    # Chart 2: what drives the prediction.
    LOG.info("Creating chart: feature influence")
    fig, ax = plt.subplots(figsize=(8, 6))
    model = best.model
    if isinstance(model, RandomForestRegressor):
        influence = pd.DataFrame(
            {"feature": FEATURE_COLS, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)
        sns.barplot(data=influence, x="importance", y="feature", ax=ax)
        ax.set_title(f"{best_name}: Feature Importance")
        ax.set_xlabel("Importance")
    else:
        influence = pd.DataFrame(
            {"feature": FEATURE_COLS, "coefficient": model.coef_}
        ).sort_values("coefficient", ascending=False)
        sns.barplot(data=influence, x="coefficient", y="feature", ax=ax)
        ax.set_title(f"{best_name}: Coefficients")
        ax.set_xlabel("Coefficient")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    path2 = f"{IMAGE_DIR}/mpg_importance_teja.png"
    fig.savefig(path2, dpi=100)
    LOG.info(f"Saved chart: {path2}")


# === Section 9. Summary ===


def summarize(
    df: pd.DataFrame,
    df_clean: pd.DataFrame,
    results: dict[str, ModelResult],
    best_name: str,
) -> None:
    """Log a brief summary."""
    LOG.info("========================")
    LOG.info("SUMMARY")
    LOG.info("========================")
    LOG.info(f"Dataset: {DATASET_NAME}")
    LOG.info(f"Original rows: {df.shape[0]}")
    LOG.info(f"Clean rows: {df_clean.shape[0]}")
    LOG.info(f"Features: {FEATURE_COLS}")
    LOG.info(f"Target: {TARGET_COL}")
    for name, r in results.items():
        LOG.info(f"{name}: MAE={r.mae:.2f} RMSE={r.rmse:.2f} R2={r.r2:.3f}")
    LOG.info(f"Chosen model: {best_name}")


# === MAIN ===


def main() -> None:
    """Run the custom cars-MPG regression workflow."""
    log_header(LOG, "ML")

    LOG.info("========================")
    LOG.info("START main()")
    LOG.info("========================")

    LOG.info("Load dataset..............")
    df = load_data()

    LOG.info("Inspect dataset...........")
    inspect_basic(df)

    LOG.info("Check data quality........")
    check_quality(df)

    LOG.info("Create clean view.........")
    df_clean = make_clean_view(df)

    LOG.info("Train and compare models..")
    results, best_name, y_test = train_models(df_clean)

    LOG.info("Predict one case..........")
    best_model = results[best_name].model
    predict_example(best_model)

    LOG.info("Create charts.............")
    make_plots(results, best_name, y_test)

    LOG.info("Summarize workflow........")
    summarize(df, df_clean, results, best_name)

    plt.show()

    LOG.info("========================")
    LOG.info("Executed successfully!")
    LOG.info("========================")


if __name__ == "__main__":
    main()
