"""Offline metrics computation: ICC, QWK, MAE, Cohen's Kappa.

STRICT LAYER SEPARATION: this module reads only the JSON result files
written by the runner plus the expert ground-truth CSV. It never imports
from grading execution code and never triggers model calls.

Usage:
    python metrics/compute_metrics.py results/<experiment_id> corpus/grades/expert_grades.csv

Notes on the deferred parameters:
- The ICC model variant (e.g. ICC(2,1) vs ICC(3,1)) is fixed after the
  pilot runs; ``icc_variant`` below is a placeholder default.
- QWK and Cohen's Kappa require integer-valued (ordinal) scores; the
  rounding/binning policy for the 0-60 total scale is likewise a pilot
  decision and is isolated in ``to_ordinal``.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:  # run as a script: python metrics/compute_metrics.py ...
    import analysis_sets as sets
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_results(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(results_dir).glob("**/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "condition_id": data["condition_id"],
                "model": data.get("model"),
                "architecture": data.get("architecture"),
                "rag_enabled": data.get("rag_enabled"),
                "essay_id": data["essay_id"],
                "lab_label": data["lab_label"],
                "repetition": data["repetition"],
                "total_score": data["total_score"],
                "parse_ok": data["parse_ok"],
                **{
                    f"crit_{cs['criterion_id']}": cs["score"]
                    for cs in data["criterion_scores"]
                },
            }
        )
    return pd.DataFrame(rows)


def load_expert_grades(csv_path: str) -> pd.Series:
    df = pd.read_csv(csv_path)
    totals = df.groupby("essay_id")["score"].sum()
    totals.name = "expert_total"
    return totals


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def to_ordinal(scores: np.ndarray) -> np.ndarray:
    """Rounding/binning policy for kappa-family metrics (pilot decision)."""
    return np.rint(scores).astype(int)


def mae(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - truth)))


def quadratic_weighted_kappa(pred: np.ndarray, truth: np.ndarray) -> float:
    from sklearn.metrics import cohen_kappa_score

    lo = int(min(pred.min(), truth.min()))
    hi = int(max(pred.max(), truth.max()))
    labels = list(range(lo, hi + 1))
    return float(
        cohen_kappa_score(truth, pred, weights="quadratic", labels=labels)
    )


def cohens_kappa(pred: np.ndarray, truth: np.ndarray) -> float:
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(truth, pred))


def icc_intra_rater(df_condition: pd.DataFrame, icc_variant: str = "ICC(A,1)") -> float:
    """Intra-rater consistency across repetitions of the same condition.

    Treats each repetition as a 'rater' in the pingouin ICC formulation
    (targets = essays, raters = repetition index). The variant choice is
    a deferred parameter; pingouin labels variants either in Shrout-Fleiss
    notation ("ICC2") or McGraw-Wong notation ("ICC(A,1)") depending on
    version, so both are accepted here.
    """
    import pingouin as pg

    equivalents = {
        "ICC1": "ICC(1,1)", "ICC2": "ICC(A,1)", "ICC3": "ICC(C,1)",
        "ICC1k": "ICC(1,k)", "ICC2k": "ICC(A,k)", "ICC3k": "ICC(C,k)",
    }
    long = df_condition[["essay_id", "repetition", "total_score"]].copy()
    result = pg.intraclass_corr(
        data=long, targets="essay_id", raters="repetition", ratings="total_score"
    )
    accepted = {icc_variant, equivalents.get(icc_variant, icc_variant)}
    reverse = {v: k for k, v in equivalents.items()}
    accepted.add(reverse.get(icc_variant, icc_variant))
    row = result.loc[result["Type"].isin(accepted)]
    return float(row["ICC"].iloc[0]) if not row.empty else float("nan")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def agreement_block(rows: pd.DataFrame, essays: set[str], expert: pd.Series) -> dict[str, float]:
    """Agreement and intra-rater statistics for one condition on one essay set.

    ``rows`` are the result rows of one condition. Only rows of essays in
    ``essays`` are used, so the caller decides the analysis set (D4).
    """
    ok = rows[rows["parse_ok"] & rows["essay_id"].isin(essays)]
    # Agreement metrics on the first repetition (policy: pilot decision).
    rep1 = ok[ok["repetition"] == 1].set_index("essay_id")
    joined = rep1.join(expert, how="inner")
    block: dict[str, float] = {"n_essays": len(joined)}
    if joined.empty:
        return block
    pred = to_ordinal(joined["total_score"].to_numpy())
    truth = to_ordinal(joined["expert_total"].to_numpy())
    block["MAE"] = mae(pred, truth)
    block["QWK"] = quadratic_weighted_kappa(pred, truth)
    block["CohensKappa"] = cohens_kappa(pred, truth)
    if ok["repetition"].nunique() > 1:
        block["ICC_intra_rater"] = icc_intra_rater(ok)
    return block


def main(results_dir: str, expert_csv: str) -> None:
    results = load_results(results_dir)
    sets.check_columns(results)
    expert = load_expert_grades(expert_csv)
    out_dir = Path(results_dir)

    rows = []
    for model in sorted(results["model"].unique()):
        reps = sets._repetitions(results, model)
        _, set_a = sets.set_a(results, model)
        set_b = sets.set_b(results, model)
        for condition_id, group in results[results["model"] == model].groupby("condition_id"):
            base = {"model": model, "condition_id": condition_id,
                    "parse_fail_rate": 1 - group["parse_ok"].mean()}
            # Main analysis, SRQ1 and SRQ2: baseline conditions on Set A.
            if not group["rag_enabled"].iloc[0]:
                rows.append({"analysis": "main_set_A", **base,
                             **agreement_block(group, set_a, expert)})
            # Main analysis, SRQ3: all six conditions on Set B.
            if set_b is not None:
                rows.append({"analysis": "main_set_B", **base,
                             **agreement_block(group, set_b[1], expert)})
            # Sensitivity analysis (D4 addition of 2026-10-13): own valid set.
            own = sets.valid_essays(results, condition_id, group["essay_id"].unique(), reps)
            rows.append({"analysis": "sensitivity_own_valid_set", **base,
                         **agreement_block(group, own, expert)})

    report = pd.DataFrame(rows).sort_values(["analysis", "model", "condition_id"])
    print(report.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    report.to_csv(out_dir / "metrics_report.csv", index=False)
    sets.case_numbers(results).to_csv(out_dir / "case_numbers.csv", index=False)
    sets.exclusions_by_architecture(results).to_csv(
        out_dir / "exclusions_by_architecture.csv", index=False)
    sets.failures_by_lab_and_band(results, expert).to_csv(
        out_dir / "failures_by_lab_and_band.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
