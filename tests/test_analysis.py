import unittest

import pandas as pd

from engagement_tier_survival.analysis import (
    ColumnConfig,
    build_survival_frame,
    build_time_varying_cox_rows,
    classify_user_paths,
    first_stage_entries,
    kaplan_meier_curve,
    load_snapshots,
    prepare_snapshots,
    transition_events,
    transition_matrix,
)


class EngagementTierAnalysisTest(unittest.TestCase):
    def setUp(self):
        rows = [
            ("u1", "a1", "Inactive", "2026-01-01", None, False, 0),
            ("u1", "a1", "New", "2026-01-02", 1, False, 0),
            ("u1", "a1", "Casual", "2026-01-04", 3, False, 0),
            ("u1", "a1", "Core", "2026-01-06", 5, True, 0),
            ("u2", "a1", "New", "2026-01-02", 1, False, 0),
            ("u2", "a1", "Core", "2026-01-03", 2, True, 0),
            ("u3", "a2", "New", "2026-01-02", 1, False, 0),
            ("u3", "a2", "New", "2026-01-12", 11, True, 40),
            ("u4", "a3", "New", "2026-01-02", 1, False, 0),
            ("u4", "a3", "Casual", "2026-01-03", 2, False, 0),
            ("u4", "a3", "Inactive", "2026-01-04", None, False, 1),
            ("u4", "a3", "Casual", "2026-01-05", 4, True, 0),
        ]
        self.columns = ColumnConfig()
        raw = pd.DataFrame(
            rows,
            columns=[
                "user_id",
                "acct_id",
                "user_category_persona",
                "effective_begin_date",
                "day_of_journey",
                "is_current_record",
                "days_inactive",
            ],
        )
        self.snapshots = prepare_snapshots(raw, self.columns)

    def test_first_stage_entries(self):
        entries = first_stage_entries(self.snapshots, self.columns)
        u1 = entries.set_index("user_id").loc["u1"]
        self.assertEqual(str(u1["first_new_date"].date()), "2026-01-02")
        self.assertEqual(str(u1["first_casual_date"].date()), "2026-01-04")
        self.assertEqual(u1["first_core_day_of_journey"], 5)

    def test_transition_matrix_marks_skips_and_reactivation(self):
        events = transition_events(self.snapshots, self.columns)
        matrix = transition_matrix(events, "user_id")

        new_to_core = matrix[(matrix["source_stage"] == "New") & (matrix["target_stage"] == "Core")].iloc[0]
        self.assertEqual(new_to_core["transition_kind"], "skip_up")
        self.assertEqual(new_to_core["unique_users"], 1)

        inactive_to_casual = matrix[
            (matrix["source_stage"] == "Inactive") & (matrix["target_stage"] == "Casual")
        ].iloc[0]
        self.assertEqual(inactive_to_casual["transition_kind"], "reactivation_or_activation")

    def test_path_classification(self):
        user_paths, path_summary = classify_user_paths(self.snapshots, self.columns)
        paths = user_paths.set_index("user_id")
        self.assertTrue(paths.loc["u2", "has_skip_up"])
        self.assertTrue(paths.loc["u4", "has_regression"])
        self.assertTrue(paths.loc["u4", "returns_from_inactive"])
        self.assertEqual(path_summary["users"].sum(), 4)

    def test_survival_counts_skip_as_threshold_conversion(self):
        survival = build_survival_frame(
            self.snapshots,
            self.columns,
            transitions=[("New", "Casual")],
            clock="activity",
            churn_inactive_days=30,
        )
        rows = survival.set_index("user_id")
        self.assertTrue(rows.loc["u1", "event_observed"])
        self.assertTrue(rows.loc["u2", "event_observed"])
        self.assertEqual(rows.loc["u2", "duration"], 2)
        self.assertFalse(rows.loc["u3", "event_observed"])
        self.assertEqual(rows.loc["u3", "censor_reason"], "inactive_before_conversion")

    def test_kaplan_meier_curve(self):
        survival = build_survival_frame(
            self.snapshots,
            self.columns,
            transitions=[("New", "Casual")],
            clock="activity",
            churn_inactive_days=30,
        )
        km = kaplan_meier_curve(survival)
        self.assertEqual(km.iloc[0]["survival_probability"], 1.0)
        final_probability = km.sort_values("time").iloc[-1]["survival_probability"]
        self.assertGreaterEqual(final_probability, 0.0)
        self.assertLessEqual(final_probability, 1.0)

    def test_survival_frame_entry_time_uses_source_day_on_activity_clock(self):
        survival = build_survival_frame(
            self.snapshots,
            self.columns,
            transitions=[("New", "Casual")],
            clock="activity",
        )
        rows = survival.set_index("user_id")
        # u1 enters New at day_of_journey 1, converts to Casual at day 3.
        self.assertEqual(rows.loc["u1", "entry_time"], 1)
        self.assertEqual(rows.loc["u1", "duration"], 3)

    def test_kaplan_meier_left_truncation_excludes_late_entrants(self):
        rows = [
            # early entrant: New at day 1, Casual at day 2
            ("e1", "a1", "New", "2026-01-01", 1, False, 0),
            ("e1", "a1", "Casual", "2026-01-02", 2, True, 0),
            # late entrant: New at day 10, Casual at day 12
            ("e2", "a2", "New", "2026-01-10", 10, False, 0),
            ("e2", "a2", "Casual", "2026-01-12", 12, True, 0),
        ]
        raw = pd.DataFrame(rows, columns=[
            "user_id", "acct_id", "user_category_persona",
            "effective_begin_date", "day_of_journey", "is_current_record", "days_inactive",
        ])
        snapshots = prepare_snapshots(raw, self.columns)
        survival = build_survival_frame(
            snapshots, self.columns, transitions=[("New", "Casual")], clock="activity"
        )
        km = kaplan_meier_curve(survival)
        at_time_2 = km[km["time"] == 2].iloc[0]
        # Without left truncation the late entrant (entry day 10) would wrongly
        # be counted at risk at time 2, giving at_risk == 2.
        self.assertEqual(at_time_2["at_risk"], 1)
        self.assertEqual(at_time_2["events"], 1)

    def test_non_numeric_days_inactive_does_not_crash(self):
        rows = [
            ("u5", "a4", "New", "2026-01-02", 1, False, "n/a"),
            ("u5", "a4", "New", "2026-01-20", 19, True, "n/a"),
        ]
        raw = pd.DataFrame(rows, columns=[
            "user_id", "acct_id", "user_category_persona",
            "effective_begin_date", "day_of_journey", "is_current_record", "days_inactive",
        ])
        snapshots = prepare_snapshots(raw, self.columns)
        survival = build_survival_frame(
            snapshots, self.columns, transitions=[("New", "Casual")], clock="activity"
        )
        u5 = survival.set_index("user_id").loc["u5"]
        self.assertFalse(u5["event_observed"])
        # unparseable days_inactive coerces to NaN, so the churn threshold is not met
        self.assertEqual(u5["censor_reason"], "right_censored")

    def test_build_time_varying_cox_rows(self):
        rows = [
            ("u1", "a1", "New", "2026-01-01", 1, False, 0, 0.1),
            ("u1", "a1", "Casual", "2026-01-03", 3, True, 0, 0.5),
        ]
        raw = pd.DataFrame(rows, columns=[
            "user_id", "acct_id", "user_category_persona",
            "effective_begin_date", "day_of_journey", "is_current_record",
            "days_inactive", "usage_depth_score",
        ])
        snapshots = prepare_snapshots(raw, self.columns)
        cox = build_time_varying_cox_rows(
            snapshots,
            self.columns,
            covariates=["usage_depth_score"],
            transitions=[("New", "Casual")],
            clock="source",
            lag_rows=1,
        )
        self.assertEqual(len(cox), 1)
        interval = cox.iloc[0]
        self.assertEqual(interval["start"], 0)
        self.assertEqual(interval["stop"], 2)
        self.assertTrue(interval["event"])
        # covariate is lagged by one row: the Casual interval carries the prior New value
        self.assertEqual(interval["usage_depth_score"], 0.1)

    def test_cox_preserves_event_under_tied_journey_days(self):
        rows = [
            ("u1", "a1", "New", "2026-01-01", 5, False, 0, 0.2),
            # same day_of_journey as the source row -> tied stop on the source clock
            ("u1", "a1", "Casual", "2026-01-02", 5, True, 0, 0.4),
        ]
        raw = pd.DataFrame(rows, columns=[
            "user_id", "acct_id", "user_category_persona",
            "effective_begin_date", "day_of_journey", "is_current_record",
            "days_inactive", "usage_depth_score",
        ])
        snapshots = prepare_snapshots(raw, self.columns)
        cox = build_time_varying_cox_rows(
            snapshots,
            self.columns,
            covariates=["usage_depth_score"],
            transitions=[("New", "Casual")],
            clock="source",
            lag_rows=1,
        )
        self.assertEqual(len(cox), 1)
        interval = cox.iloc[0]
        self.assertTrue(interval["event"])
        self.assertGreater(interval["stop"], interval["start"])

    def test_empty_input_does_not_crash(self):
        raw = pd.DataFrame(columns=[
            "user_id", "acct_id", "user_category_persona",
            "effective_begin_date", "day_of_journey", "is_current_record", "days_inactive",
        ])
        snapshots = prepare_snapshots(raw, self.columns)

        self.assertTrue(first_stage_entries(snapshots, self.columns).empty)
        self.assertTrue(transition_events(snapshots, self.columns).empty)
        user_paths, path_summary = classify_user_paths(snapshots, self.columns)
        self.assertTrue(user_paths.empty)
        self.assertTrue(path_summary.empty)
        survival = build_survival_frame(snapshots, self.columns)
        self.assertTrue(survival.empty)
        self.assertTrue(kaplan_meier_curve(survival).empty)

    def test_load_snapshots_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_snapshots("/nonexistent/path/does_not_exist.csv")


if __name__ == "__main__":
    unittest.main()
