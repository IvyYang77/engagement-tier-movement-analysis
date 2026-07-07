# Engagement Tier Movement Analysis

This project turns a daily user snapshot table into reusable analysis outputs for engagement-tier movement:

- first observed entry date/day into each ladder stage
- full transition matrix, including skips, regressions, and returns from `Inactive`
- per-user path classifications
- adjacent-transition survival rows
- Kaplan-Meier curve points
- optional time-varying Cox model inputs and fits

The default ladder is:

```text
Inactive -> New -> Casual -> Core -> Power User -> Elite Power User
```

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[analysis]"
```

For a minimal run without Cox fitting or plots:

```bash
python -m pip install -e .
```

## Input Data

The CLI expects one row per user per day. By default it looks for these columns:

- `user_id`
- `acct_id`
- `user_category_persona`
- `effective_begin_date`
- `day_of_journey`
- `is_current_record`
- `days_inactive`

You can override column names with CLI flags. Excel files are supported, but for the 1M-row production extract CSV or parquet will be faster and less fragile.

## Run

```bash
engagement-tier-survival \
  --input work_users_history.csv \
  --output-dir outputs/engagement_tier_survival \
  --clock activity \
  --churn-inactive-days 30 \
  --plot \
  --fit-cox
```

If using the workbook directly:

```bash
engagement-tier-survival \
  --input work_users_history.xlsx \
  --sheet Sheet1 \
  --output-dir outputs/engagement_tier_survival
```

Useful overrides:

```bash
engagement-tier-survival \
  --input path/to/snapshots.csv \
  --user-col user_uuid \
  --account-col account_id \
  --category-col user_category_persona \
  --date-col effective_begin_date \
  --day-col day_of_journey \
  --output-dir outputs/engagement_tier_survival
```

## Outputs

The output directory contains:

- `first_stage_entries.csv`: one row per user with first entry date/day into each stage.
- `transition_events.csv`: every observed day-over-day persona change.
- `transition_matrix.csv`: transition counts and unique-user counts by source/target.
- `user_paths.csv`: one row per user with compact path labels and skip/regression flags.
- `path_summary.csv`: path-level counts.
- `survival_rows.csv`: one row per user per adjacent transition at risk.
- `km_curve_points.csv`: Kaplan-Meier step points by transition.
- `cox_time_varying_rows.csv`: optional long-format covariate rows for Cox modeling.
- `cox_time_varying_summary.csv`: optional fitted Cox coefficients when `lifelines` is installed and `--fit-cox` is passed.
- `km_survival_curves.png`: optional combined KM plot when `--plot` is passed and `matplotlib` is installed.

## Notes

- `day_of_journey` is treated as the activity clock. Rows where it is null are allowed, especially for `Inactive`.
- Adjacent transition survival treats reaching the target stage or any higher stage as an event. For example, `New -> Core` counts as a conversion for the `New -> Casual` threshold while still appearing as a skip in the transition matrix.
- Non-converters with `days_inactive >= --churn-inactive-days` are flagged as `inactive_before_conversion`; others remain right-censored.
- Time-varying Cox rows use lagged covariates by default so same-day persona labels do not leak into the predictors.

## Test

```bash
python -m unittest
```
