"""Independent checks against small, hand-specified artificial examples."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from revision import cgm, comparison, followup, models
from revision.common import KEY, VAT, group, residual
from src.synthetic import make_inputs


class GlucoseChecks(unittest.TestCase):
    def test_interpolation_has_bracketing_limit(self):
        seconds = [60, 900, 2700, 6300, 7200, 7600]
        values = [50, 100, 200, 100, 50, 200]
        t, x = cgm.grid(np.array(seconds), np.array(values), 45)
        np.testing.assert_array_equal(t, np.arange(900, 7201, 900))
        np.testing.assert_allclose(x, [100, 150, 200, np.nan, np.nan, np.nan, 100, 50])
        _, tight = cgm.grid(np.array(seconds), np.array(values), 15)
        self.assertTrue(np.isnan(tight[1]))

    def test_hourly_windows_never_cross_a_gap(self):
        x = np.tile([50.0, 60.0, 70.0, 80.0], 60)
        out = cgm.metrics(x)
        self.assertEqual(out["mag60"], 0)
        self.assertGreater(out["mag15"], 0)
        x[100] = np.nan
        x[101:] += 100
        self.assertEqual(cgm.metrics(x)["mag60"], 0)
        self.assertGreater(np.nanmean(abs(x[4:] - x[:-4])), 0)

    def test_whole_person_qc_precedes_duplicate_collapse(self):
        raw = pd.DataFrame(
            {"id": ["A", "A", "B", "B"], "time": [0, 0, 0, 1], "gl": [50, 350, 40, 300]}
        )
        selected, excluded = cgm.select_traces(raw, False)
        self.assertEqual(excluded, {"A"})
        self.assertEqual(set(selected.id), {"B"})

    def test_timing_eligibility_and_controls(self):
        ids = pd.Series([f"SYNTHETIC_TEST_{i}" for i in range(6)])
        for comparison_cohort in (True, False):
            raw = cgm.make_traces(ids, np.random.default_rng(23), comparison_cohort)
            metrics, frames, bad = cgm.process(raw, comparison_cohort)
            self.assertEqual(bad, {ids.iloc[1]})
            self.assertFalse(metrics.loc[metrics.id == ids.iloc[0], "eligible"].any())
            self.assertTrue(metrics.loc[metrics.id == ids.iloc[2], "eligible"].all())
            self.assertTrue(
                all(
                    (
                        np.diff(pd.to_datetime(f.time, utc=True).astype("int64"))
                        == 900_000_000_000
                    ).all()
                    for f in frames
                )
            )
            if comparison_cohort:
                self.assertTrue(
                    all(
                        pd.to_datetime(f.time, utc=True).min() > cgm.ANCHOR
                        and pd.to_datetime(f.time, utc=True).max()
                        < pd.Timestamp("2000-01-15", tz="UTC")
                        for f in frames
                    )
                )
            else:
                v = metrics.loc[metrics.id == ids.iloc[3]].set_index("variant")
                self.assertTrue(v.loc["primary", "eligible"])
                self.assertFalse(v.loc["after24h", "eligible"])

    def test_missing_duplicate_misaligned_and_corrupt_R_values_rejected(self):
        row = {k: 2.0 for k in cgm.METRICS if k != "mage_iglu"}
        py = pd.DataFrame([dict(row, id="A", variant="primary", eligible=True)])
        r = pd.DataFrame(
            [
                {
                    "id": "A",
                    "variant": "primary",
                    "mage_iglu": 3.0,
                    "mage_rGV_segments": 4.0,
                    "rGV_modd": 2.0,
                    "rGV_conga24": 2.0,
                }
            ]
        )
        self.assertEqual(len(cgm.combine_r(py, r)), 1)
        for wrong in [
            r.iloc[:0],
            r.assign(id="B"),
            r.assign(mage_iglu=np.nan),
            pd.concat([r, r]),
            r.assign(rGV_modd=4),
        ]:
            with self.assertRaises((ValueError, AssertionError)):
                cgm.combine_r(py, wrong)

    def test_no_fallback_without_R(self):
        with (
            patch("revision.cgm.subprocess.run", side_effect=FileNotFoundError),
            self.assertRaisesRegex(RuntimeError, "R preflight failed"),
        ):
            cgm.check_r("missing")


class RevisionChecks(unittest.TestCase):
    def test_folds_separate_ids_and_reference_excludes_heldout(self):
        a = make_inputs(42)[0]
        seen = []
        for tr, te in models.folds(a):
            train = a.iloc[tr]
            test = a.iloc[te].copy()
            self.assertTrue(set(train[KEY]).isdisjoint(test[KEY]))
            expected = residual(train, test, "bmi")
            test.iloc[0, test.columns.get_loc(VAT)] += 10000
            np.testing.assert_array_equal(
                residual(train, test, "bmi")[1:], expected[1:]
            )
            seen.extend(te)
        self.assertEqual(sorted(seen), list(range(len(a))))
        with self.assertRaises(ValueError):
            list(models.folds(pd.concat([a, a])))
        np.testing.assert_array_equal(
            group(np.array([-2, -1, 1, 2])), ["below", "expected", "expected", "above"]
        )

    def test_different_references_exercise_different_groups(self):
        a = make_inputs(42)[0]
        z1 = group(residual(a, a, "bmi"))
        z2 = group(residual(a, a, "bt_hba1c"))
        self.assertTrue((z1 != z2).any())
        for z in [z1, z2]:
            self.assertEqual(set(z), {"above", "expected", "below"})

    def test_revised_clinical_model_order(self):
        # Tree split ties can change when moving BP before BMI.
        a = make_inputs(42)[0]
        with (
            patch(
                "revision.models.regress", side_effect=RuntimeError("captured")
            ) as fit,
            self.assertRaisesRegex(RuntimeError, "captured"),
        ):
            models.clinical_models(None, a)
        sets = fit.call_args.args[2]
        first = ["age_years", "is_female", "bmi", "height", "weight", "sbp", "dbp"]
        self.assertEqual(sets["source_anthropometry"], first)
        self.assertEqual(
            sets["source_circumferences"],
            first + ["waist_circumference", "hip_circumference", "waist_to_hip_ratio"],
        )

    def test_ppt_selection_is_pre_intervention(self):
        b = make_inputs(42)[1]
        d = comparison.baseline(b, np.random.default_rng(202))
        self.assertTrue(d[KEY].is_unique)
        self.assertTrue(d.blood_lag.ge(0).all() and d.body_lag.ge(0).all())
        np.testing.assert_allclose(d.homa_ir, b.homa_ir)

    def test_landmark_and_ambiguous_first_event(self):
        ids = ["pre", "early", "late", "unknown", "censored"]
        base = pd.DataFrame({KEY: ids, "last": [1000] * 5, "vat_z": np.zeros(5)})
        records = pd.DataFrame(
            {
                KEY: ["pre", "early", "late", "unknown", "unknown"],
                "day": [-1, 90, 91, 300, 500],
                "known_onset": [True, True, True, False, True],
                "code": ["DB92"] * 5,
            }
        )
        a = followup.risk_set(base, records, ("DB92",))
        self.assertEqual(set(a[KEY]), {"late", "unknown", "censored"})
        self.assertEqual(a.event.sum(), 2)
        b = followup.risk_set(base, records, ("DB92",), True).set_index(KEY)
        self.assertEqual(b.event.sum(), 1)
        self.assertEqual(b.loc["unknown", "duration"], 300)
        self.assertEqual(b.loc["censored", "duration"], 1000)

    def test_future_diabetes_retained_and_prediabetes_allowed(self):
        a = make_inputs(42)[0]
        base, events = followup.make_events(a, np.random.default_rng(20))
        ref = followup.baseline_frame(base, events)
        self.assertNotIn(base[KEY].iloc[6], set(ref[KEY]))
        self.assertIn(base[KEY].iloc[7], set(ref[KEY]))
        after = events[events.day > 90]
        self.assertTrue(bool(set(after.loc[after.code == "5A11", KEY]) & set(ref[KEY])))

    def test_sparse_events_never_fit(self):
        frame = pd.DataFrame(
            {"event": [1] * 24, "contrast": [0] * 21 + [1] * 3, "duration": [200] * 24}
        )
        with patch(
            "revision.followup.PHReg", side_effect=AssertionError("unexpected model")
        ):
            self.assertEqual(followup.estimate(frame, ["contrast"])["status"], "sparse")


if __name__ == "__main__":
    unittest.main()
