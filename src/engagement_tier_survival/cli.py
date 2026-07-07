from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .analysis import (
    DEFAULT_COVARIATE_CANDIDATES,
    adjacent_transitions,
    available_covariates,
    build_survival_frame,
    build_time_varying_cox_rows,
    classify_user_paths,
    first_stage_entries,
    fit_time_varying_cox,
    infer_column_config,
    kaplan_meier_curve,
    load_snapshots,
    prepare_snapshots,
    transition_events,
    transition_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze engagement-tier movement from daily user snapshots.",
    )
    parser.add_argument("--input", required=True, help="Path to .xlsx, .csv, .tsv, or .parquet snapshot data.")
    parser.add_argument("--sheet", default=None, help="Excel sheet name or zero-based index. Defaults to first sheet.")
    parser.add_argument("--output-dir", default="outputs/engagement_tier_survival", help="Directory for CSV/plot outputs.")

    parser.add_argument("--user-col", default=None)
    parser.add_argument("--account-col", default=None)
    parser.add_argument("--category-col", default=None)
    parser.add_argument("--date-col", default=None)
    parser.add_argument("--day-col", default=None)
    parser.add_argument("--is-current-col", default=None)
    parser.add_argument("--days-inactive-col", default=None)

    parser.add_argument("--clock", choices=["activity", "source"], default="activity")
    parser.add_argument("--churn-inactive-days", type=int, default=30)
    parser.add_argument(
        "--exclude-inactive-transition",
        action="store_true",
        help="Exclude Inactive -> New from survival rows and KM curves.",
    )
    parser.add_argument(
        "--covariates",
        nargs="*",
        default=None,
        help="Time-varying covariates for Cox rows. Defaults to known score/percentile columns if present.",
    )
    parser.add_argument("--cox-clock", choices=["activity", "source"], default="source")
    parser.add_argument("--covariate-lag-rows", type=int, default=1)
    parser.add_argument("--fit-cox", action="store_true", help="Fit lifelines CoxTimeVaryingFitter summaries.")
    parser.add_argument("--plot", action="store_true", help="Write a combined KM survival plot when matplotlib is installed.")
    return parser.parse_args()


def _sheet_value(sheet: str | None) -> str | int | None:
    if sheet is None:
        return None
    try:
        return int(sheet)
    except ValueError:
        return sheet


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"wrote {path} ({len(df):,} rows)")


def _plot_km(km_rows: pd.DataFrame, output_path: Path, clock: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping --plot output")
        return

    fig, ax = plt.subplots(figsize=(11, 7))
    for transition, rows in km_rows.groupby("transition", sort=False):
        rows = rows.sort_values("time")
        ax.step(rows["time"], rows["survival_probability"], where="post", label=transition)
    ax.set_xlabel("Day of journey" if clock == "activity" else "Days since source entry")
    ax.set_ylabel("Probability not yet converted")
    ax.set_title("Kaplan-Meier Survival by Engagement Transition")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"wrote {output_path}")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_snapshots(args.input, sheet_name=_sheet_value(args.sheet))
    columns = infer_column_config(
        raw,
        user_col=args.user_col,
        account_col=args.account_col,
        category_col=args.category_col,
        date_col=args.date_col,
        day_col=args.day_col,
        is_current_col=args.is_current_col,
        days_inactive_col=args.days_inactive_col,
    )
    snapshots = prepare_snapshots(raw, columns)
    transitions = adjacent_transitions(include_inactive_transition=not args.exclude_inactive_transition)

    first_entries = first_stage_entries(snapshots, columns)
    _write_csv(first_entries, output_dir / "first_stage_entries.csv")

    events = transition_events(snapshots, columns)
    _write_csv(events, output_dir / "transition_events.csv")
    _write_csv(transition_matrix(events, columns.user_id), output_dir / "transition_matrix.csv")

    user_paths, path_summary = classify_user_paths(snapshots, columns)
    _write_csv(user_paths, output_dir / "user_paths.csv")
    _write_csv(path_summary, output_dir / "path_summary.csv")

    survival_rows = build_survival_frame(
        snapshots,
        columns,
        transitions=transitions,
        clock=args.clock,
        churn_inactive_days=args.churn_inactive_days,
    )
    _write_csv(survival_rows, output_dir / "survival_rows.csv")

    km_rows = kaplan_meier_curve(survival_rows)
    _write_csv(km_rows, output_dir / "km_curve_points.csv")
    if args.plot:
        _plot_km(km_rows, output_dir / "km_survival_curves.png", args.clock)

    covariates = args.covariates
    if covariates is None:
        covariates = available_covariates(snapshots, DEFAULT_COVARIATE_CANDIDATES)

    if covariates:
        cox_rows = build_time_varying_cox_rows(
            snapshots,
            columns,
            covariates=covariates,
            transitions=adjacent_transitions(include_inactive_transition=False),
            clock=args.cox_clock,
            lag_rows=args.covariate_lag_rows,
        )
        _write_csv(cox_rows, output_dir / "cox_time_varying_rows.csv")
        if args.fit_cox:
            try:
                cox_summary = fit_time_varying_cox(cox_rows, covariates)
            except RuntimeError as exc:
                print(str(exc))
            else:
                _write_csv(cox_summary, output_dir / "cox_time_varying_summary.csv")
    else:
        print("no covariate columns found; skipping Cox time-varying rows")


if __name__ == "__main__":
    main()
