import unittest

import pandas as pd

from engagement_tier_survival.analysis import (
    ColumnConfig,
    build_survival_frame,
    classify_user_paths,
    first_stage_entries,
    kaplan_meier_curve,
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


if __name__ == "__main__":
    unittest.main()
