from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


STAGE_ORDER: list[str] = [
    "Inactive",
    "New",
    "Casual",
    "Core",
    "Power User",
    "Elite Power User",
]
STAGE_RANK: dict[str, int] = {stage: i for i, stage in enumerate(STAGE_ORDER)}

DEFAULT_COVARIATE_CANDIDATES: tuple[str, ...] = (
    "usage_depth_score",
    "usage_depth_percentile",
    "login_frequency_score",
    "login_frequency_percentile",
    "feature_adoption_score",
    "feature_adoption_percentile",
    "login_ratio",
    "feature_adoption_ratio",
)


@dataclass(frozen=True)
class ColumnConfig:
    user_id: str = "user_id"
    account_id: str | None = "acct_id"
    category: str = "user_category_persona"
    snapshot_date: str = "effective_begin_date"
    day_of_journey: str = "day_of_journey"
    is_current_record: str | None = "is_current_record"
    days_inactive: str | None = "days_inactive"


def load_snapshots(path: str | Path, sheet_name: str | int | None = None) -> pd.DataFrame:
    """Load a daily snapshot table from xlsx, csv, tsv, or parquet."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    suffix = input_path.suffix.lower()

    try:
        if suffix in {".xlsx", ".xlsm", ".xls"}:
            read_kwargs = {"sheet_name": 0 if sheet_name is None else sheet_name}
            return pd.read_excel(input_path, **read_kwargs)
        if suffix == ".csv":
            return pd.read_csv(input_path)
        if suffix == ".tsv":
            return pd.read_csv(input_path, sep="\t")
        if suffix == ".parquet":
            return pd.read_parquet(input_path)
    except Exception as exc:
        if suffix in {".xlsx", ".xlsm", ".xls"}:
            raise RuntimeError(
                "Could not read the Excel workbook. For large daily snapshots, export the "
                "source sheet to CSV or parquet and rerun with --input pointing there."
            ) from exc
        raise RuntimeError(f"Could not read snapshot file {input_path}: {exc}") from exc

    raise ValueError(f"Unsupported input extension: {input_path.suffix}")


def infer_column_config(
    df: pd.DataFrame,
    *,
    user_col: str | None = None,
    account_col: str | None = None,
    category_col: str | None = None,
    date_col: str | None = None,
    day_col: str | None = None,
    is_current_col: str | None = None,
    days_inactive_col: str | None = None,
) -> ColumnConfig:
    """Infer column names from common aliases, with explicit overrides winning."""
    columns = set(df.columns)

    def pick(explicit: str | None, aliases: Sequence[str], required: bool) -> str | None:
        if explicit:
            if explicit not in columns:
                raise KeyError(f"Column override does not exist: {explicit}")
            return explicit
        for alias in aliases:
            if alias in columns:
                return alias
        if required:
            raise KeyError(f"Could not infer required column from aliases: {aliases}")
        return None

    return ColumnConfig(
        user_id=pick(user_col, ("user_id", "user_uuid", "user_key", "id"), True),
        account_id=pick(account_col, ("acct_id", "account_id", "account_uuid"), False),
        category=pick(
            category_col,
            ("user_category_persona", "category_persona", "engagement_tier", "persona"),
            True,
        ),
        snapshot_date=pick(date_col, ("effective_begin_date", "snapshot_date", "as_of_date", "date"), True),
        day_of_journey=pick(day_col, ("day_of_journey", "journey_day", "days_of_journey"), True),
        is_current_record=pick(is_current_col, ("is_current_record", "current_record"), False),
        days_inactive=pick(days_inactive_col, ("days_inactive", "days_since_active"), False),
    )


def prepare_snapshots(
    df: pd.DataFrame,
    columns: ColumnConfig,
    stage_order: Sequence[str] = STAGE_ORDER,
) -> pd.DataFrame:
    """Normalize types, validate stages, and sort snapshots into user timelines."""
    required = [columns.user_id, columns.category, columns.snapshot_date, columns.day_of_journey]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    snapshots = df.copy()
    snapshots[columns.snapshot_date] = pd.to_datetime(snapshots[columns.snapshot_date], errors="coerce")
    snapshots[columns.day_of_journey] = pd.to_numeric(snapshots[columns.day_of_journey], errors="coerce")
    if columns.days_inactive and columns.days_inactive in snapshots.columns:
        snapshots[columns.days_inactive] = pd.to_numeric(snapshots[columns.days_inactive], errors="coerce")

    if snapshots[columns.snapshot_date].isna().any():
        bad_count = int(snapshots[columns.snapshot_date].isna().sum())
        raise ValueError(f"{bad_count} rows have unparseable snapshot dates")

    rank = {stage: i for i, stage in enumerate(stage_order)}
    snapshots["_stage_rank"] = snapshots[columns.category].map(rank)
    unknown = sorted(snapshots.loc[snapshots["_stage_rank"].isna(), columns.category].dropna().unique())
    if unknown:
        raise ValueError(f"Unknown stage labels: {unknown}")

    sort_cols = [columns.user_id, columns.snapshot_date, columns.day_of_journey]
    snapshots = snapshots.sort_values(sort_cols, na_position="first").reset_index(drop=True)
    return snapshots


def stage_slug(stage: str) -> str:
    return stage.lower().replace(" ", "_").replace("-", "_")


def _optional_value(row: pd.Series, column: str | None) -> object:
    if column is None or column not in row.index:
        return np.nan
    return row[column]


def first_stage_entries(
    snapshots: pd.DataFrame,
    columns: ColumnConfig,
    stage_order: Sequence[str] = STAGE_ORDER,
) -> pd.DataFrame:
    """Reduce daily snapshots to one row per user with first entry into each stage."""
    rows: list[dict[str, object]] = []
    if snapshots.empty:
        return pd.DataFrame(rows)
    cutoff_date = snapshots[columns.snapshot_date].max()

    for user_id, user_rows in snapshots.groupby(columns.user_id, sort=False):
        user_rows = user_rows.sort_values([columns.snapshot_date, columns.day_of_journey], na_position="first")
        first_row = user_rows.iloc[0]
        last_row = user_rows.iloc[-1]
        active_rows = user_rows[user_rows[columns.day_of_journey].notna()]

        row: dict[str, object] = {
            columns.user_id: user_id,
            "dataset_cutoff_date": cutoff_date,
            "first_seen_date": first_row[columns.snapshot_date],
            "last_seen_date": last_row[columns.snapshot_date],
            "first_activity_date": active_rows[columns.snapshot_date].min() if not active_rows.empty else pd.NaT,
            "first_activity_day_of_journey": active_rows[columns.day_of_journey].min() if not active_rows.empty else np.nan,
            "last_day_of_journey": active_rows[columns.day_of_journey].max() if not active_rows.empty else np.nan,
            "current_category": last_row[columns.category],
            "current_stage_rank": last_row["_stage_rank"],
            "is_current_record": _optional_value(last_row, columns.is_current_record),
            "days_inactive": _optional_value(last_row, columns.days_inactive),
        }
        if columns.account_id:
            row[columns.account_id] = _optional_value(first_row, columns.account_id)

        for stage in stage_order:
            stage_rows = user_rows[user_rows[columns.category] == stage]
            slug = stage_slug(stage)
            if stage_rows.empty:
                row[f"first_{slug}_date"] = pd.NaT
                row[f"first_{slug}_day_of_journey"] = np.nan
                continue

            stage_first = stage_rows.iloc[0]
            row[f"first_{slug}_date"] = stage_first[columns.snapshot_date]
            row[f"first_{slug}_day_of_journey"] = stage_first[columns.day_of_journey]

        rows.append(row)

    return pd.DataFrame(rows)


def transition_events(snapshots: pd.DataFrame, columns: ColumnConfig) -> pd.DataFrame:
    """Return all observed day-over-day persona changes."""
    ordered = snapshots.sort_values([columns.user_id, columns.snapshot_date, columns.day_of_journey], na_position="first")
    events = ordered.copy()
    grouped = events.groupby(columns.user_id, sort=False)
    events["source_stage"] = grouped[columns.category].shift()
    events["source_stage_rank"] = grouped["_stage_rank"].shift()
    events["source_date"] = grouped[columns.snapshot_date].shift()
    events["source_day_of_journey"] = grouped[columns.day_of_journey].shift()
    events["target_stage"] = events[columns.category]
    events["target_stage_rank"] = events["_stage_rank"]
    events["target_date"] = events[columns.snapshot_date]
    events["target_day_of_journey"] = events[columns.day_of_journey]
    events["rank_delta"] = events["target_stage_rank"] - events["source_stage_rank"]

    events = events[
        events["source_stage"].notna()
        & events["target_stage"].notna()
        & (events["source_stage"] != events["target_stage"])
    ].copy()

    events["transition_kind"] = np.select(
        [
            events["rank_delta"] > 1,
            events["rank_delta"] == 1,
            events["rank_delta"] < 0,
        ],
        ["skip_up", "adjacent_up", "regression"],
        default="other",
    )
    events.loc[
        (events["source_stage"] == "Inactive") & (events["target_stage"] != "Inactive"),
        "transition_kind",
    ] = "reactivation_or_activation"

    cols = [
        columns.user_id,
        "source_stage",
        "target_stage",
        "source_date",
        "target_date",
        "source_day_of_journey",
        "target_day_of_journey",
        "source_stage_rank",
        "target_stage_rank",
        "rank_delta",
        "transition_kind",
    ]
    if columns.account_id and columns.account_id in events.columns:
        cols.insert(1, columns.account_id)
    return events[cols].reset_index(drop=True)


def transition_matrix(events: pd.DataFrame, user_col: str) -> pd.DataFrame:
    """Summarize transition counts and user counts by source and target stage."""
    if events.empty:
        return pd.DataFrame(
            columns=[
                "source_stage",
                "target_stage",
                "transition_count",
                "unique_users",
                "rank_delta",
                "transition_kind",
            ]
        )

    matrix = (
        events.groupby(["source_stage", "target_stage"], dropna=False)
        .agg(transition_count=(user_col, "size"), unique_users=(user_col, "nunique"))
        .reset_index()
    )
    matrix["rank_delta"] = matrix["target_stage"].map(STAGE_RANK) - matrix["source_stage"].map(STAGE_RANK)
    matrix["transition_kind"] = np.select(
        [
            matrix["rank_delta"] > 1,
            matrix["rank_delta"] == 1,
            matrix["rank_delta"] < 0,
        ],
        ["skip_up", "adjacent_up", "regression"],
        default="other",
    )
    matrix.loc[
        (matrix["source_stage"] == "Inactive") & (matrix["target_stage"] != "Inactive"),
        "transition_kind",
    ] = "reactivation_or_activation"
    return matrix.sort_values(["source_stage", "target_stage"]).reset_index(drop=True)


def classify_user_paths(
    snapshots: pd.DataFrame,
    columns: ColumnConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify each user's observed path through the stage ladder."""
    rows: list[dict[str, object]] = []

    for user_id, user_rows in snapshots.groupby(columns.user_id, sort=False):
        user_rows = user_rows.sort_values([columns.snapshot_date, columns.day_of_journey], na_position="first")
        stages = user_rows[columns.category].tolist()
        compressed = [stages[0]]
        for stage in stages[1:]:
            if stage != compressed[-1]:
                compressed.append(stage)

        ranks = [STAGE_RANK[stage] for stage in compressed]
        deltas = [target - source for source, target in zip(ranks, ranks[1:])]
        returns_from_inactive = any(
            compressed[i] == "Inactive" and compressed[i - 1] != "Inactive" and compressed[i + 1] != "Inactive"
            for i in range(1, len(compressed) - 1)
        )

        row = {
            columns.user_id: user_id,
            "path": " -> ".join(compressed),
            "path_length": len(compressed),
            "starting_category": compressed[0],
            "final_category": compressed[-1],
            "max_category": max(compressed, key=lambda stage: STAGE_RANK[stage]),
            "max_stage_rank": max(ranks),
            "has_skip_up": any(delta > 1 for delta in deltas),
            "has_regression": any(delta < 0 for delta in deltas),
            "returns_from_inactive": returns_from_inactive,
        }
        if columns.account_id:
            row[columns.account_id] = _optional_value(user_rows.iloc[0], columns.account_id)
        rows.append(row)

    user_paths = pd.DataFrame(rows)
    if user_paths.empty:
        summary_columns = [
            "path",
            "starting_category",
            "final_category",
            "max_category",
            "has_skip_up",
            "has_regression",
            "returns_from_inactive",
            "users",
        ]
        return user_paths, pd.DataFrame(columns=summary_columns)
    path_summary = (
        user_paths.groupby(
            ["path", "starting_category", "final_category", "max_category", "has_skip_up", "has_regression", "returns_from_inactive"],
            dropna=False,
        )
        .agg(users=(columns.user_id, "nunique"))
        .reset_index()
        .sort_values("users", ascending=False)
    )
    return user_paths, path_summary


def adjacent_transitions(
    stage_order: Sequence[str] = STAGE_ORDER,
    include_inactive_transition: bool = True,
) -> list[tuple[str, str]]:
    pairs = list(zip(stage_order, stage_order[1:]))
    if include_inactive_transition:
        return pairs
    return pairs[1:]


def _last_non_null_day(rows: pd.DataFrame, day_col: str) -> float:
    days = rows[day_col].dropna()
    if days.empty:
        return 0.0
    return float(days.iloc[-1])


def _duration(
    endpoint_day: float | int | None,
    source_day: float | int | None,
    clock: str,
) -> float:
    endpoint = 0.0 if pd.isna(endpoint_day) else float(endpoint_day)
    if clock == "activity":
        return max(endpoint, 0.0)
    source = 0.0 if pd.isna(source_day) else float(source_day)
    return max(endpoint - source, 0.0)


def build_survival_frame(
    snapshots: pd.DataFrame,
    columns: ColumnConfig,
    transitions: Iterable[tuple[str, str]] | None = None,
    *,
    clock: str = "activity",
    churn_inactive_days: int = 30,
) -> pd.DataFrame:
    """Build one row per at-risk user per adjacent stage threshold."""
    if clock not in {"activity", "source"}:
        raise ValueError("clock must be 'activity' or 'source'")

    if transitions is None:
        transitions = adjacent_transitions()

    rows: list[dict[str, object]] = []
    if snapshots.empty:
        return pd.DataFrame(rows)
    cutoff_date = snapshots[columns.snapshot_date].max()

    for user_id, user_rows in snapshots.groupby(columns.user_id, sort=False):
        user_rows = user_rows.sort_values([columns.snapshot_date, columns.day_of_journey], na_position="first")
        last_row = user_rows.iloc[-1]

        for source_stage, target_stage in transitions:
            source_rank = STAGE_RANK[source_stage]
            target_rank = STAGE_RANK[target_stage]
            source_rows = user_rows[user_rows["_stage_rank"] == source_rank]
            if source_rows.empty:
                continue

            source_position = source_rows.index[0]
            source_row = user_rows.loc[source_position]
            post_source = user_rows.loc[source_position:]
            event_rows = post_source[post_source["_stage_rank"] >= target_rank]

            observed = not event_rows.empty
            if observed:
                endpoint_row = event_rows.iloc[0]
                endpoint_day = endpoint_row[columns.day_of_journey]
                endpoint_date = endpoint_row[columns.snapshot_date]
                censor_reason = "converted"
            else:
                endpoint_row = post_source.iloc[-1]
                endpoint_day = _last_non_null_day(post_source, columns.day_of_journey)
                endpoint_date = endpoint_row[columns.snapshot_date]
                days_inactive = _optional_value(endpoint_row, columns.days_inactive)
                inactive_by_threshold = (
                    pd.notna(days_inactive)
                    and float(days_inactive) >= churn_inactive_days
                    and endpoint_row["_stage_rank"] < target_rank
                )
                censor_reason = "inactive_before_conversion" if inactive_by_threshold else "right_censored"

            row = {
                columns.user_id: user_id,
                "transition": f"{source_stage} -> {target_stage}",
                "source_stage": source_stage,
                "target_stage": target_stage,
                "dataset_cutoff_date": cutoff_date,
                "source_entry_date": source_row[columns.snapshot_date],
                "source_entry_day_of_journey": source_row[columns.day_of_journey],
                "event_observed": bool(observed),
                "event_date": endpoint_date if observed else pd.NaT,
                "event_day_of_journey": endpoint_day if observed else np.nan,
                "censor_date": pd.NaT if observed else endpoint_date,
                "entry_time": _duration(
                    source_row[columns.day_of_journey], source_row[columns.day_of_journey], clock
                ),
                "duration": _duration(endpoint_day, source_row[columns.day_of_journey], clock),
                "clock": clock,
                "censor_reason": censor_reason,
                "current_category": last_row[columns.category],
                "current_stage_rank": last_row["_stage_rank"],
                "is_current_record": _optional_value(last_row, columns.is_current_record),
                "days_inactive": _optional_value(last_row, columns.days_inactive),
            }
            if columns.account_id:
                row[columns.account_id] = _optional_value(source_row, columns.account_id)
            rows.append(row)

    return pd.DataFrame(rows)


def kaplan_meier_curve(
    survival_rows: pd.DataFrame,
    *,
    duration_col: str = "duration",
    event_col: str = "event_observed",
    group_col: str = "transition",
    entry_col: str = "entry_time",
) -> pd.DataFrame:
    """Compute Kaplan-Meier step points without requiring lifelines.

    When ``entry_col`` is present each subject enters the risk set at its entry
    time (delayed entry / left truncation), so a user who begins a transition
    later in their journey is not treated as at risk before it is observed.
    Absent the column, every subject is assumed at risk from time 0.
    """
    curves: list[dict[str, object]] = []
    if survival_rows.empty:
        return pd.DataFrame(
            columns=[group_col, "time", "at_risk", "events", "censored", "survival_probability"]
        )

    for group, group_rows in survival_rows.groupby(group_col, sort=False):
        durations = pd.to_numeric(group_rows[duration_col], errors="coerce")
        observed = group_rows[event_col].fillna(False).astype(bool)
        if entry_col in group_rows.columns:
            entries = pd.to_numeric(group_rows[entry_col], errors="coerce").fillna(0.0)
        else:
            entries = pd.Series(0.0, index=group_rows.index)
        valid = durations.notna()
        durations = durations[valid]
        observed = observed[valid]
        entries = entries[valid]

        survival_probability = 1.0
        curves.append(
            {
                group_col: group,
                "time": 0.0,
                "at_risk": int(len(durations)),
                "events": 0,
                "censored": 0,
                "survival_probability": survival_probability,
            }
        )

        for time in sorted(durations.unique()):
            at_risk = int(((entries < time) & (durations >= time)).sum())
            events = int(((durations == time) & observed).sum())
            censored = int(((durations == time) & ~observed).sum())
            if at_risk > 0 and events > 0:
                survival_probability *= max(0.0, 1.0 - events / at_risk)
            curves.append(
                {
                    group_col: group,
                    "time": float(time),
                    "at_risk": at_risk,
                    "events": events,
                    "censored": censored,
                    "survival_probability": survival_probability,
                }
            )

    return pd.DataFrame(curves)


def available_covariates(df: pd.DataFrame, candidates: Sequence[str] = DEFAULT_COVARIATE_CANDIDATES) -> list[str]:
    return [column for column in candidates if column in df.columns]


def build_time_varying_cox_rows(
    snapshots: pd.DataFrame,
    columns: ColumnConfig,
    *,
    covariates: Sequence[str],
    transitions: Iterable[tuple[str, str]] | None = None,
    clock: str = "source",
    lag_rows: int = 1,
) -> pd.DataFrame:
    """Build a long-format dataset suitable for lifelines.CoxTimeVaryingFitter."""
    if clock not in {"activity", "source"}:
        raise ValueError("clock must be 'activity' or 'source'")
    if transitions is None:
        transitions = adjacent_transitions(include_inactive_transition=False)

    missing = [column for column in covariates if column not in snapshots.columns]
    if missing:
        raise KeyError(f"Missing covariate columns: {missing}")

    rows: list[dict[str, object]] = []

    for user_id, user_rows in snapshots.groupby(columns.user_id, sort=False):
        user_rows = user_rows.sort_values([columns.snapshot_date, columns.day_of_journey], na_position="first").copy()
        for covariate in covariates:
            # Lag the covariate to avoid look-ahead, then carry the last observed
            # value forward so a single missing reading does not drop the event row
            # (fit_time_varying_cox drops rows with any NaN covariate).
            user_rows[f"{covariate}_lag"] = (
                pd.to_numeric(user_rows[covariate], errors="coerce").shift(lag_rows).ffill()
            )

        for source_stage, target_stage in transitions:
            source_rank = STAGE_RANK[source_stage]
            target_rank = STAGE_RANK[target_stage]
            source_rows = user_rows[user_rows["_stage_rank"] == source_rank]
            if source_rows.empty:
                continue

            source_position = source_rows.index[0]
            source_row = user_rows.loc[source_position]
            post_source = user_rows.loc[source_position:].copy()
            event_positions = post_source.index[post_source["_stage_rank"] >= target_rank].tolist()
            endpoint_position = event_positions[0] if event_positions else post_source.index[-1]
            at_risk = post_source.loc[:endpoint_position]
            if len(at_risk) < 2:
                continue

            prior_stop = _duration(
                at_risk.iloc[0][columns.day_of_journey],
                source_row[columns.day_of_journey],
                clock,
            )
            for _, interval_row in at_risk.iloc[1:].iterrows():
                stop = _duration(
                    interval_row[columns.day_of_journey],
                    source_row[columns.day_of_journey],
                    clock,
                )
                is_event = bool(
                    interval_row.name == endpoint_position and interval_row["_stage_rank"] >= target_rank
                )
                if stop <= prior_stop:
                    # Drop non-advancing intervals, but never lose the event: tied
                    # journey days would otherwise silently discard the conversion.
                    if not is_event:
                        continue
                    stop = prior_stop + 1e-6

                event = is_event
                out = {
                    "id": f"{source_stage}->{target_stage}:{user_id}",
                    columns.user_id: user_id,
                    "transition": f"{source_stage} -> {target_stage}",
                    "source_stage": source_stage,
                    "target_stage": target_stage,
                    "start": prior_stop,
                    "stop": stop,
                    "event": event,
                }
                if columns.account_id:
                    out[columns.account_id] = _optional_value(source_row, columns.account_id)
                for covariate in covariates:
                    out[covariate] = interval_row[f"{covariate}_lag"]
                rows.append(out)
                prior_stop = stop

    return pd.DataFrame(rows)


def fit_time_varying_cox(
    cox_rows: pd.DataFrame,
    covariates: Sequence[str],
) -> pd.DataFrame:
    """Fit Cox time-varying models by transition if lifelines is installed."""
    try:
        from lifelines import CoxTimeVaryingFitter
    except ImportError as exc:
        raise RuntimeError("Install lifelines or run without --fit-cox") from exc

    if cox_rows.empty:
        return pd.DataFrame()

    summaries: list[pd.DataFrame] = []
    for transition, rows in cox_rows.groupby("transition", sort=False):
        selected = rows[["id", "start", "stop", "event", *covariates]]
        model_rows = selected.dropna()
        dropped_events = int(selected["event"].sum()) - int(model_rows["event"].sum())
        if dropped_events > 0:
            warnings.warn(
                f"{transition}: dropped {dropped_events} event row(s) with missing covariates",
                RuntimeWarning,
                stacklevel=2,
            )
        if model_rows["event"].sum() < 5 or model_rows["id"].nunique() < 10:
            continue
        fitter = CoxTimeVaryingFitter()
        fitter.fit(model_rows, id_col="id", start_col="start", stop_col="stop", event_col="event")
        summary = fitter.summary.reset_index().rename(columns={"index": "covariate"})
        summary.insert(0, "transition", transition)
        summaries.append(summary)

    if not summaries:
        return pd.DataFrame()
    return pd.concat(summaries, ignore_index=True)
