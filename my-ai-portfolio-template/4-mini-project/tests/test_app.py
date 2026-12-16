import json
import unittest

import pandas as pd

from app import (
    build_risk_candidates,
    parse_retention_actions,
    parse_risk_factors,
    prepare_dataset,
    summarize_dataset,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "department": ["Sales"] * 5 + ["IT"] * 5,
                "overtime": ["Yes"] * 5 + ["No"] * 5,
                "job_satisfaction": [1] * 5 + [2] * 5,
                "attrition": ["Yes", "Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No", "No"],
            }
        )

    def test_prepare_dataset_normalizes_categories_and_validates_columns(self):
        raw = self.data.copy()
        raw["department"] = raw["department"].str.lower()
        raw["overtime"] = raw["overtime"].str.lower()
        raw["attrition"] = raw["attrition"].str.lower()

        prepared, errors = prepare_dataset(raw)

        self.assertEqual(errors, [])
        self.assertEqual(prepared["attrition"].tolist()[0], "Yes")
        missing, errors = prepare_dataset(raw.drop(columns=["overtime"]))
        self.assertIsNone(missing)
        self.assertIn("overtime", errors[0])

    def test_prepare_dataset_rejects_empty_and_invalid_values(self):
        empty, empty_errors = prepare_dataset(pd.DataFrame(columns=self.data.columns))
        invalid_data = self.data.copy()
        invalid_data.loc[0, "job_satisfaction"] = 8
        invalid, invalid_errors = prepare_dataset(invalid_data)

        self.assertIsNone(empty)
        self.assertIn("no data rows", empty_errors[0])
        self.assertIsNone(invalid)
        self.assertIn("whole-number levels", invalid_errors[0])

    def test_pandas_summaries_and_top_risk_candidates(self):
        prepared, errors = prepare_dataset(self.data)
        self.assertEqual(errors, [])
        metrics, tables = summarize_dataset(prepared)
        candidates = build_risk_candidates(tables)

        self.assertEqual(metrics["total_employees"], 10)
        self.assertEqual(metrics["attrition_count"], 5)
        self.assertEqual(metrics["overall_attrition_rate_pct"], 50.0)
        self.assertEqual(len(candidates), 3)
        self.assertTrue(all(candidate["sample_size"] >= 5 for candidate in candidates))
        self.assertEqual(tables["overtime"].iloc[0]["overtime"], "Yes")
        self.assertEqual(candidates[2]["candidate_id"], "job_satisfaction:1")


class AIOutputTests(unittest.TestCase):
    def test_risk_factors_must_reference_all_computed_candidates(self):
        candidates = [
            {"candidate_id": "department:Sales"},
            {"candidate_id": "overtime:Yes"},
            {"candidate_id": "job_satisfaction:1"},
        ]
        response = {
            "risk_factors": [
                {"candidate_id": candidate["candidate_id"], "reason": "Observed rate is elevated."}
                for candidate in candidates
            ]
        }

        parsed = parse_risk_factors(json.dumps(response), candidates)
        self.assertEqual(len(parsed), 3)

        response["risk_factors"][0]["candidate_id"] = "uncomputed:segment"
        with self.assertRaises(ValueError):
            parse_risk_factors(json.dumps(response), candidates)

    def test_retention_actions_require_three_complete_json_objects(self):
        actions = [
            {"action": f"Action {index}", "target_group": "Team", "reason": "Aggregate trend"}
            for index in range(3)
        ]

        self.assertEqual(len(parse_retention_actions(json.dumps({"actions": actions}))), 3)
        with self.assertRaises(ValueError):
            parse_retention_actions(json.dumps({"actions": actions[:2]}))


if __name__ == "__main__":
    unittest.main()
