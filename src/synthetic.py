"""Generate test frames from code-defined columns and artificial number grids only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .features import compute_derived_clinical, compute_ir_surrogates


# Each column gets a separate shuffle of the same tiny set of tokens.
# Hit each five-year age bin, give each plotted BMI and HbA1c subgroup
# two distinct values, keep LAP positive and exercise both residual tails.
TOKENS = (2, 3, 4, 5, 6, 7, 8, 9)
SPECIAL = {
    "age_years": tuple(range(30, 81, 5)),
    "bmi": (10, 20, 25, 29, 50, 100),
    "bt_hba1c": (1, 2, 6, 6.25, 9),
    "waist_circumference": (100, 200, 300, 400),
    "total_scan_vat_mass": (1, *range(5, 18), 21),
}
PRIMARY_ROWS = 1000
COMPARISON_ROWS = 200


def new_output(path: Path) -> Path:
    """Keep run artifacts outside this checkout, even via a symlink."""
    root = path.expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Choose a fresh output folder outside the source directory")
    root.mkdir(parents=True, exist_ok=False)
    return root


def shuffled(rng, n, tokens=TOKENS):
    return rng.permutation(np.resize(np.asarray(tokens, dtype=float), n))


def primitive_rows(rng: np.random.Generator, *, comparison: bool) -> pd.DataFrame:
    """Generate independent columns before applying formulas or filters."""
    prefix = "SYNTHETIC_B" if comparison else "SYNTHETIC_A"
    n = COMPARISON_ROWS if comparison else PRIMARY_ROWS
    fields = {
        "age_years", "bmi", "waist_circumference", "bt_triglycerides",
        "bt_hdl_cholesterol", "bt_hba1c", "bt_glucose", *config.ALL_IGLU,
    }
    if comparison:
        fields.add("bt_insulin_0min")
    else:
        for domain in config.CLINICAL_DOMAINS.values():
            fields.update(domain["vars"])
        for group in config.TABLE1_VARIABLES.values():
            fields.update(group)
        fields.update(config.ANTHROPOMETRIC_MODEL_FEATURES)
        fields.update({"hip_circumference", "body_comp_gynoid_region_percent_fat",
                       "bt_creatinine"})
        fields.difference_update({"is_female", "egfr"})

    data = {field: shuffled(rng, n, SPECIAL.get(field, TOKENS)) for field in sorted(fields)}
    data["participant_id"] = [f"{prefix}_{i:04d}" for i in range(n)]
    data["gender"] = rng.permutation(["Male", "Female"] * (n // 2))
    return pd.DataFrame(data)


def make_cohort(rng: np.random.Generator, *, comparison: bool) -> pd.DataFrame:
    data = primitive_rows(rng, comparison=comparison)
    if not comparison:
        data["waist_to_hip_ratio"] = data["waist_circumference"] / data["hip_circumference"]
    else:
        data["RegistrationCode"] = data["participant_id"]
    return compute_ir_surrogates(compute_derived_clinical(data))


def make_inputs(seed: int):
    """Make the three input tables and a toy selection log with no file reads."""
    primary_rng, comparison_rng, nmr_rng = np.random.default_rng(seed).spawn(3)
    primary = make_cohort(primary_rng, comparison=False)
    comparison = make_cohort(comparison_rng, comparison=True)
    flow = [{"step": "Artificial input records", "n_remaining": len(primary), "n_excluded": 0}]
    for step, keep in [
        ("Restrict age 35-75 years", primary.age_years.between(*config.AGE_RANGE)),
        ("Exclude HbA1c >= 6.5%", primary.bt_hba1c < config.HBA1C_DIABETES_THRESHOLD),
    ]:
        primary = primary.loc[keep.loc[primary.index]]
        flow.append({"step": step, "n_remaining": len(primary),
                     "n_excluded": flow[-1]["n_remaining"] - len(primary)})

    # Deliberately scramble row order, omit half the keys and exercise missing-value paths.
    ids = nmr_rng.permutation(primary.participant_id.to_numpy())[::2]
    nmr = pd.DataFrame({"participant_id": ids})
    for index in range(20):
        values = shuffled(nmr_rng, len(ids))
        values[nmr_rng.choice(len(ids), 5, replace=False)] = np.nan
        nmr[f"toy_{index:02d}"] = values
    return primary.reset_index(drop=True), comparison, nmr, flow


def write_inputs(directory: Path, seed: int) -> None:
    directory.mkdir()
    primary, comparison, nmr, flow = make_inputs(seed)
    primary.to_parquet(directory / "hpp_cohort.parquet", index=False)
    comparison.to_parquet(directory / "pnp3_cohort.parquet", index=False)
    nmr.to_parquet(directory / "nightingale.parquet", index=False)
    (directory / "exclusion_flow.json").write_text(json.dumps({"hpp": flow}, indent=2))


def export_examples(destination: Path) -> None:
    """Rebuild the two seed-42 CSVs from scratch, with no input files."""
    frames = []
    for group, n, rng in zip(
        ("A", "B"),
        (PRIMARY_ROWS, COMPARISON_ROWS),
        np.random.default_rng(42).spawn(2),
    ):
        frame = primitive_rows(rng, comparison=group == "B")
        # The revised analysis computes glucose metrics from artificial traces.
        frame = frame.drop(columns=frame.filter(regex="^iglu_").columns)
        keys = [f"SYNTHETIC_{group}_{i:04d}" for i in range(n)]
        if frame.pop("participant_id").tolist() != keys:
            raise ValueError("Unexpected synthetic keys")
        gender = frame.pop("gender")
        if sorted(gender) != ["Female"] * (n // 2) + ["Male"] * (n // 2):
            raise ValueError("Unexpected synthetic labels")
        # Check every numeric column against its fixed grid before exporting.
        for column, data in frame.items():
            expect = np.resize(np.asarray(SPECIAL.get(column, TOKENS), dtype=float), n)
            if not np.array_equal(np.sort(data), np.sort(expect)):
                raise ValueError(f"Unexpected test values for {column}")
        frame.insert(0, "gender", gender)
        frame.insert(0, "participant_id", keys)
        frames.append((f"synthetic_{group}.csv", frame))
    root = new_output(destination)
    for filename, frame in frames:
        frame.to_csv(root / filename, index=False, lineterminator="\n", float_format="%g")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=export_examples.__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New folder outside the checkout")
    export_examples(parser.parse_args().out)
