# ml-04-regression

[![Workflow Guide](https://img.shields.io/badge/Pro--Guide-pro--analytics--02-green)](https://denisecase.github.io/pro-analytics-02/workflow-b-apply-example-project/)
[![Python 3.14](https://img.shields.io/badge/python-3.14%2B-blue?logo=python)](./pyproject.toml)
[![MIT](https://img.shields.io/badge/license-see%20LICENSE-yellow.svg)](./LICENSE)

> Professional Python project: building and evaluating regression models.

## Project Description

This project focuses on learning to build models that predict a number.

We learn to:

- train and evaluate a regression model
  (e.g., linear regression, decision tree regressor)
- read regression metrics: MAE, RMSE, R^2
- interpret what the model learned
- compare models and choose the better one

## Example Notebook + Your Notebook

Keep the example notebook as it is.
Either copy it or use it to build a new notebook that ends in _yourname.
See [docs/your-files.md] for more.

Links:

- [ml_04_case.ipynb](notebooks/ml_04_case.ipynb)

## Working Files

You'll work with these areas:

- **data/raw** - raw data for exploration (only if you add a dataset)
- **docs/** - project narrative and documentation
- **src/mlstudio/** - the app is an example; run only (no need to modify)
- **notebooks/** - interactive analysis
- **pyproject.toml** - update authorship & links
- **zensical.toml** - update authorship & links

## My Files (Phase 4)

I copied the example module and made one small technical change to my copy.
The example files are unchanged and still run.

| Example (unchanged)         | My copy                           |
| --------------------------- | --------------------------------- |
| `src/mlstudio/app_case.py`  | `src/mlstudio/app_teja.py`   |
| `tests/test_app_case.py`    | `tests/test_app_teja.py`     |

Run mine with:

```shell
uv run python -m mlstudio.app_teja
```

**What I changed:** the example evaluates the model with MAE and R-squared only,
even though the project description promises MAE, RMSE, and R-squared.
I added RMSE (root mean squared error) to `train_model()` and logged the
difference between RMSE and MAE.

**Why:** RMSE and MAE are both measured in score points, so they compare
directly, but RMSE squares each error before averaging. That makes a few large
misses raise RMSE much more than they raise MAE. The gap between them tells me
whether my error is spread evenly across students or concentrated in a few bad
predictions.

**Result:** on the 3 held-out test rows the model reports
`MAE 0.48`, `RMSE 0.53`, `R-squared 1.00`, with an RMSE-minus-MAE gap of `0.06`.
The tiny gap says the errors are evenly spread with no single bad outlier
prediction, which matches the near-perfect R-squared on this small, clean,
almost perfectly linear 10-row dataset.

## My Custom Project (Phase 5)

I built a custom regression project that predicts a car's **fuel efficiency
(MPG)** from its specifications and compares two models to choose the better one.

- **Data:** `data/raw/mpg_teja.csv` - 398 real cars (the classic auto-MPG
  dataset, saved from `seaborn.load_dataset("mpg")`)
- **Target:** `mpg` (miles per gallon)
- **Features:** cylinders, displacement, horsepower, weight, acceleration,
  model_year
- **Models compared:** `LinearRegression` vs `RandomForestRegressor`

Run it:

```shell
uv run python -m mlstudio.app_mpg_teja
```

**Result:** the RandomForest won on every metric and was chosen.

| Model            | MAE      | RMSE     | R-squared |
| ---------------- | -------- | -------- | --------- |
| LinearRegression | 2.51     | 3.19     | 0.799     |
| **RandomForest** | **1.75** | **2.47** | **0.879** |

![RandomForest predicted vs actual MPG](./docs/images/mpg_pred_vs_actual_teja.png)

![RandomForest feature importance - engine displacement matters most](./docs/images/mpg_importance_teja.png)

Full write-up: [docs/index.md](docs/index.md#phase-5-custom-project).

## Instructions (pro-analytics-02)

Follow the
[step-by-step workflow guide](https://denisecase.github.io/pro-analytics-02/workflow-b-apply-example-project/)
to complete:

1. Phase 1. **Start & Run**
2. Phase 2. **Change Authorship**
3. Phase 3. **Read & Understand**
4. Phase 4. **Modify**
5. Phase 5. **Apply**

## Challenges

Challenges are expected.
Sometimes instructions may not quite match your operating system.
When issues occur, share screenshots, error messages, and details about what you tried.
Working through issues is part of implementing professional projects.

## Success

After completing Phase 1. **Start & Run**, you'll have your own GitHub project,
with the example notebook executed and committed,
and running the example module will print out:

```shell
========================
Executed successfully!
========================
```

A new file `project.log` will appear in the root project folder.

## Command Reference

<details>
<summary>Show command reference</summary>

### In a machine terminal (open in your `Repos` folder)

After you get a copy of this repo in your own GitHub account,
open a machine terminal in your `Repos` folder:

```shell
# Replace username with YOUR GitHub username.
git clone https://github.com/vnallam09/ml-04-regression

cd ml-04-regression
code .
```

### In a VS Code terminal

These are listed for convenience.
For best results, follow the detailed instructions in
[pro-analytics-02 guide](https://denisecase.github.io/pro-analytics-02/).

```shell
uv self update
uv python pin 3.14
uv lock --upgrade
uv sync --extra dev --extra docs --upgrade

uvx pre-commit install
uvx pre-commit autoupdate

git add -A
uvx pre-commit run --all-files
# repeat if changes were made
uvx pre-commit run --all-files

# run the example module to verify the environment (.venv/)
uv run python -m mlstudio.app_case

# run my module (Phase 4 modification)
uv run python -m mlstudio.app_teja

# run my custom project (Phase 5)
uv run python -m mlstudio.app_mpg_teja

# run common chores
uv run ruff format .
uv run ruff check . --fix
uv run python -m pyright
uv run python -m pytest
uv run python -m zensical build

# save progress
git add -A
git commit -m "update"
git push -u origin main
```

</details>

## Notes

- Use the **UP ARROW** and **DOWN ARROW** in the terminal to scroll through past commands.
- Use `CTRL+f` to find (and replace) text within a file.
- You do not need to add to or modify `tests/`. They are provided for example only.
- Many files are silent helpers. Explore as you like, but nothing is required.
- You do NOT need to understand everything; understanding builds naturally over time.

## Troubleshooting >>>

If you see something like this in your terminal: `>>>` or `...`
You accidentally started Python interactive mode.
It happens.
Press `Ctrl+c` (both keys together) or `Ctrl+Z` then `Enter` on Windows.

## Example Output (Can Remove this Section after You Verify)

```shell
| INFO | ML | Summarize workflow........
| INFO | ML | ========================
| INFO | ML | SUMMARY
| INFO | ML | ========================
| INFO | ML | Dataset: hours_scores_case
| INFO | ML | Original rows: 10
| INFO | ML | Clean rows: 10
| INFO | ML | Features: ['hours_studied', 'practice_quizzes', 'attendance_pct', 'sleep_hours', 'prior_score']
| INFO | ML | Target: score
| INFO | ML | ----- in a script, call plt.show() once at the end to display all charts -----
| INFO | ML | ----- in a script, CLOSE the chart windows with the close button to CONTINUE -----
| INFO | ML | Workflow complete
| INFO | ML | IMPORTANT: This script creates chart windows.
| INFO | ML | Close chart windows and terminate this process with CTRL+c as needed.
| INFO | ML | ========================
| INFO | ML | Executed successfully!
| INFO | ML | ========================
```

## Findings and Visuals

Take screenshots of your charts and provide them here with a discussion.
In Markdown, display a figure by using:
an exclamation mark immediately followed by square brackets containing a useful caption
immediately followed by parentheses containing the relative path to your figure.
Note: When you start typing the path with a dot (.) for "here, in this directory",
the IDE may help complete the path.

In your custom project, follow this example, but

- your figures and narrative should reflect your work,
- this `README.md` should include your commands, process, and visuals, and
- `docs/index.md` should include your narrative.

Remove unnecessary instructional comments in your custom files.

Update figures to present interesting results from your custom project:

![Provide a Useful Caption](./docs/images/Figure_1.png)

![Provide a Useful Caption](./docs/images/Figure_2.png)

## Project Documentation

Additional project instructions, terms, and notes:

[docs/index.md](docs/index.md)

## Citation

[CITATION.cff](./CITATION.cff)

## License

[MIT](./LICENSE)
