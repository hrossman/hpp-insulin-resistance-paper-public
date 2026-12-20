"""Known answers and regression checks for the source-only example."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.s06_validation import create_matched_cohort_11
from scripts.s08_metabolomics import load_nightingale_features
from src import config, synthetic
from src.features import compute_ir_surrogates


class TestSynthetic(unittest.TestCase):
    def test_reproducible_without_input_files(self):
        with patch("pandas.read_csv", side_effect=AssertionError("external CSV")), \
                patch("pandas.read_parquet", side_effect=AssertionError("external parquet")):
            a, b, nmr, flow = synthetic.make_inputs(42)
            repeated = synthetic.make_inputs(42)
            other = synthetic.make_inputs(43)
        for first, second in zip((a, b, nmr), repeated):
            pd.testing.assert_frame_equal(first, second)
            self.assertTrue(first.participant_id.str.startswith("SYNTHETIC_").all())
            self.assertTrue(first.participant_id.is_unique)
        self.assertFalse(b.bt_glucose.equals(other[1].bt_glucose))
        self.assertEqual(flow[-1]["n_remaining"], len(a))
        self.assertEqual(flow[0]["n_remaining"] + len(b), 1200)
        self.assertTrue(set(nmr.participant_id) < set(a.participant_id))
        self.assertTrue(set(a.participant_id).isdisjoint(b.participant_id))
        self.assertNotIn("total_scan_vat_mass", b)
        self.assertTrue(a.homa_ir.isna().all())
        self.assertTrue(b.homa_ir.notna().all())

    def test_tiny_input_alphabets(self):
        a, b, nmr, _ = synthetic.make_inputs(42)
        for df in (a, b):
            for name in (*config.ALL_IGLU, "bt_glucose", "bt_hdl_cholesterol", "bt_triglycerides"):
                self.assertEqual(set(df[name]), set(synthetic.TOKENS))
            for name, values in synthetic.SPECIAL.items():
                if name in df:
                    self.assertTrue(set(df[name]).issubset(values))
            self.assertFalse(df.bt_glucose.equals(df.bt_triglycerides))
        for field in nmr.columns.drop("participant_id"):
            self.assertEqual(set(nmr[field].dropna()), set(synthetic.TOKENS))

    def test_cutoffs_exercise_all_subgroups(self):
        a, _, _, _ = synthetic.make_inputs(42)
        for field, edges in (("bmi", [-np.inf, 25, 30, np.inf]), ("bt_hba1c", [-np.inf, 5.7, 6.5])):
            groups = pd.cut(a[field], edges, right=False)
            for level in groups.cat.categories:
                values = a.loc[groups == level, field]
                self.assertGreaterEqual(len(values), 50)
                self.assertEqual(values.nunique(), 2)

    def test_known_ratios(self):
        df = pd.DataFrame({"bt_glucose": [2.0], "bt_insulin_0min": [3.0],
                           "bt_triglycerides": [4.0], "bt_hdl_cholesterol": [2.0]})
        row = compute_ir_surrogates(df).iloc[0]
        self.assertEqual(row.tg_hdl_ratio, 2)
        self.assertAlmostEqual(row.tyg_index, np.log(4))
        self.assertAlmostEqual(row.homa_ir, 6 / 405)

    def test_exact_sex_matching_without_reuse(self):
        a = pd.DataFrame({"gender": ["Male", "Female"], "arbitrary": [1.0, 1.0]})
        b = pd.DataFrame({"gender": ["Female", "Female", "Male"], "arbitrary": [1.0] * 3})
        left, right, _ = create_matched_cohort_11(a, b, ["arbitrary"])
        self.assertEqual(len(left), 2)
        self.assertEqual(left.gender.tolist(), right.gender.tolist())
        self.assertEqual(left.gender.nunique(), 2)

    def test_shuffled_join_and_duplicate_guard(self):
        a, _, nmr, _ = synthetic.make_inputs(42)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "toy.parquet"
            nmr.to_parquet(path, index=False)
            merged, columns = load_nightingale_features(a, path)
            pd.testing.assert_frame_equal(
                merged.set_index("participant_id")[columns].sort_index(),
                nmr.set_index("participant_id").sort_index(),
            )
            pd.concat([nmr, nmr.iloc[[0]]]).to_parquet(path, index=False)
            with self.assertRaises(pd.errors.MergeError):
                load_nightingale_features(a, path)

    def test_output_must_be_new_and_outside_source_tree(self):
        checkout = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            alias = base / "checkout"
            alias.symlink_to(checkout, target_is_directory=True)
            for path in (checkout / "nested", alias / "nested"):
                with self.assertRaises(ValueError):
                    synthetic.new_output(path)
            with self.assertRaises(FileExistsError):
                synthetic.new_output(base)
            self.assertTrue(synthetic.new_output(base / "new").is_dir())

    def test_refuse_to_reuse_input_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaises(FileExistsError):
                synthetic.write_inputs(path, 42)
            self.assertEqual(list(path.iterdir()), [])


class TestRelease(unittest.TestCase):
    def test_release_files_match_seed_42_before_filtering(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "examples"
            with patch("pandas.read_csv", side_effect=AssertionError("external CSV")), \
                    patch("pandas.read_parquet", side_effect=AssertionError("external parquet")):
                synthetic.export_examples(dest)
            self.assertEqual(sorted(p.name for p in dest.iterdir()),
                             ["synthetic_A.csv", "synthetic_B.csv"])
            rngs = np.random.default_rng(42).spawn(3)
            for i, (group, n) in enumerate([("A", 1000), ("B", 200)]):
                csv = pd.read_csv(dest / f"synthetic_{group}.csv")
                self.assertEqual(csv.participant_id.tolist(),
                                 [f"SYNTHETIC_{group}_{j:04d}" for j in range(n)])
                original = synthetic.primitive_rows(rngs[i], comparison=bool(i))
                expected = [c for c in original if not c.startswith("iglu_")]
                self.assertCountEqual(csv.columns, expected)
                pd.testing.assert_frame_equal(csv, original[csv.columns], check_dtype=False)
            with self.assertRaises(FileExistsError):
                synthetic.export_examples(dest)

    def test_export_rejects_unexpected_rows_before_writing(self):
        original = synthetic.primitive_rows
        for column, value in [("participant_id", "unexpected"), ("gender", "unknown"),
                              ("bt_glucose", 654321)]:
            with self.subTest(field=column), tempfile.TemporaryDirectory() as folder:
                frame = original(np.random.default_rng(42), comparison=False)
                frame.at[0, column] = value
                dest = Path(folder) / "examples"
                with patch.object(synthetic, "primitive_rows", return_value=frame), \
                        self.assertRaises(ValueError):
                    synthetic.export_examples(dest)
                self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
