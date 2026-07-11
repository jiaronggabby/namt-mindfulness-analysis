
import unittest
import sys
import types

import pandas as pd

# The alignment helper is independent of the modeling stack. Minimal import
# stubs keep these focused tests runnable in a clean documentation environment.
statsmodels = types.ModuleType("statsmodels")
statsmodels.api = types.ModuleType("statsmodels.api")
statsmodels.api.OLS = object
sys.modules.setdefault("statsmodels", statsmodels)
sys.modules.setdefault("statsmodels.api", statsmodels.api)

miceforest = types.ModuleType("miceforest")
miceforest.ImputationKernel = object
sys.modules.setdefault("miceforest", miceforest)

xgboost = types.ModuleType("xgboost")
xgboost.XGBRegressor = object
sys.modules.setdefault("xgboost", xgboost)

sklearn = types.ModuleType("sklearn")
sklearn.linear_model = types.ModuleType("sklearn.linear_model")
sklearn.linear_model.ElasticNet = object
sklearn.preprocessing = types.ModuleType("sklearn.preprocessing")
sklearn.preprocessing.StandardScaler = object
sys.modules.setdefault("sklearn", sklearn)
sys.modules.setdefault("sklearn.linear_model", sklearn.linear_model)
sys.modules.setdefault("sklearn.preprocessing", sklearn.preprocessing)

import run_namt_analysis as analysis


class OutcomeAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.original_reader = analysis.read_workbook_sheet
        self.original_config = analysis.CONFIG
        analysis.GROUP_COL = "group"
        analysis.RECORD_ID_COL = "record_id"
        analysis.CONFIG = {
            "cases": {
                "M1G1": {"group_codes": [1], "outcome_source_sheet": "Case_M1G1"},
            }
        }

    def tearDown(self):
        analysis.read_workbook_sheet = self.original_reader
        analysis.CONFIG = self.original_config

    def test_legacy_source_is_aligned_after_reordering(self):
        clean = pd.DataFrame(
            {"record_id": ["A", "B"], "group": [1, 1], "marker": [10, 20], "M1": [1.0, 2.0]}
        )
        source = pd.DataFrame({"marker": [20, 10], "M1": [200.0, 100.0]})
        analysis.read_workbook_sheet = lambda name: source.copy()
        aligned, audit = analysis._align_outcome_source(clean, "M1G1", "M1", clean["M1"])
        self.assertEqual(aligned.loc[0], 100.0)
        self.assertEqual(aligned.loc[1], 200.0)
        self.assertTrue((audit["alignment_method"] == "shared_fields_similarity").all())

    def test_ambiguous_legacy_source_stops(self):
        clean = pd.DataFrame(
            {"record_id": ["A", "B"], "group": [1, 1], "marker": [10, 10], "M1": [1.0, 2.0]}
        )
        source = pd.DataFrame({"marker": [10, 10], "M1": [100.0, 200.0]})
        analysis.read_workbook_sheet = lambda name: source.copy()
        with self.assertRaises(ValueError):
            analysis._align_outcome_source(clean, "M1G1", "M1", clean["M1"])


if __name__ == "__main__":
    unittest.main()

