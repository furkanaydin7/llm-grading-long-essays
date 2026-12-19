"""Complete-case analysis sets and failure reporting (D4, open items 111,
112, 121).

Pure pandas over the table built from the result files; no model calls and
no import from the grading code. Every function takes the long result table
with one row per (condition, essay, repetition) and the columns
``model``, ``condition_id``, ``architecture``, ``rag_enabled``,
``essay_id``, ``lab_label``, ``repetition`` and ``parse_ok``.

Definitions (D4):
- Set A, per model: submissions valid in all baseline conditions (the three
  architectures without RAG) and in all repetitions. Used for SRQ1 and SRQ2.
- Set B, per model: GRC and Application Security submissions valid in all
  six conditions and in all repetitions. Used for SRQ3, so that the
  baseline is restricted to the same labs as the RAG conditions.
- Sensitivity sets (D4 addition of 2026-10-13): the submissions valid in all
  repetitions of one condition, evaluated per condition.
A missing result file counts as invalid, so an incomplete run cannot enlarge
a set.
"""
from __future__ import annotations

import pandas as pd

RAG_LABS = ("GRC", "Application Security")

REQUIRED_COLUMNS = (
    "model", "condition_id", "architecture", "rag_enabled",
    "essay_id", "lab_label", "repetition", "parse_ok",
)


def check_columns(results: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in results.columns]
    if missing:
        raise ValueError(f"Result table lacks columns {missing}.")
    incomplete = results[list(REQUIRED_COLUMNS)].isna().any(axis=1)
    if incomplete.any():
        raise ValueError(
            f"{int(incomplete.sum())} result records lack model, architecture "
            "or rag_enabled; they were written before 2026-10-13 and cannot "
            "be assigned to an analysis set (open item 111)."
        )


def _conditions(results: pd.DataFrame, model: str, rag: bool | None) -> list[str]:
    sub = results[results["model"] == model]
    if rag is not None:
        sub = sub[sub["rag_enabled"] == rag]
    return sorted(sub["condition_id"].unique())


def valid_essays(results: pd.DataFrame, condition_id: str, essays, repetitions) -> set[str]:
    """Essays with a parsed result in every expected repetition of a condition."""
    sub = results[(results["condition_id"] == condition_id) & results["parse_ok"]]
    counts = (
        sub[sub["repetition"].isin(repetitions)]
        .groupby("essay_id")["repetition"].nunique()
    )
    complete = set(counts[counts == len(repetitions)].index)
    return complete & set(essays)


def _repetitions(results: pd.DataFrame, model: str) -> list[int]:
    return sorted(results.loc[results["model"] == model, "repetition"].unique())


def set_a(results: pd.DataFrame, model: str) -> tuple[set[str], set[str]]:
    """Return (scope, Set A) for one model."""
    conds = _conditions(results, model, rag=False)
    scope = set(results.loc[results["condition_id"].isin(conds), "essay_id"])
    reps = _repetitions(results, model)
    valid = scope.copy()
    for c in conds:
        valid &= valid_essays(results, c, scope, reps)
    return scope, valid


def set_b(results: pd.DataFrame, model: str) -> tuple[set[str], set[str]] | None:
    """Return (scope, Set B) for one model, or None if it has no RAG condition."""
    rag_conds = _conditions(results, model, rag=True)
    if not rag_conds:
        return None
    in_rag = results["condition_id"].isin(rag_conds) & results["lab_label"].isin(RAG_LABS)
    scope = set(results.loc[in_rag, "essay_id"])
    reps = _repetitions(results, model)
    valid = scope.copy()
    for c in _conditions(results, model, rag=None):
        valid &= valid_essays(results, c, scope, reps)
    return scope, valid


def case_numbers(results: pd.DataFrame) -> pd.DataFrame:
    """Case numbers before and after exclusion for both sets (D4)."""
    rows = []
    for model in sorted(results["model"].unique()):
        scope, valid = set_a(results, model)
        rows.append({"model": model, "set": "A", "n_in_scope": len(scope),
                     "n_valid": len(valid), "n_excluded": len(scope - valid)})
        b = set_b(results, model)
        if b is not None:
            scope, valid = b
            rows.append({"model": model, "set": "B", "n_in_scope": len(scope),
                         "n_valid": len(valid), "n_excluded": len(scope - valid)})
    return pd.DataFrame(rows)


def exclusions_by_architecture(results: pd.DataFrame) -> pd.DataFrame:
    """Set A exclusions per baseline condition (open item 121).

    ``n_invalid`` counts the submissions invalid in this condition;
    ``n_excluded_only_by_this`` counts those valid in every other baseline
    condition, i.e. excluded from Set A by this architecture alone.
    """
    rows = []
    for model in sorted(results["model"].unique()):
        conds = _conditions(results, model, rag=False)
        scope, _ = set_a(results, model)
        reps = _repetitions(results, model)
        valid = {c: valid_essays(results, c, scope, reps) for c in conds}
        for c in conds:
            others = scope.copy()
            for o in conds:
                if o != c:
                    others &= valid[o]
            rows.append({
                "model": model,
                "condition_id": c,
                "architecture": results.loc[results["condition_id"] == c, "architecture"].iloc[0],
                "n_invalid": len(scope - valid[c]),
                "n_excluded_only_by_this": len(others - valid[c]),
            })
    return pd.DataFrame(rows)


def expert_quartiles(expert_totals: pd.Series, essays) -> pd.Series:
    """Quartile of the expert total for each essay (D4 addition, item 112).

    Cut points are the quartiles over the essays in ``essays``. The expert
    totals are left-skewed with ties, so adjacent quartiles can coincide;
    ``duplicates='drop'`` then merges them and the report shows the bands
    that remain, each labelled by its interval.
    """
    totals = expert_totals.reindex(sorted(set(essays))).dropna()
    bands = pd.qcut(totals, q=4, duplicates="drop")
    return bands.astype(str).rename("expert_band")


def failures_by_lab_and_band(results: pd.DataFrame, expert_totals: pd.Series) -> pd.DataFrame:
    """Failed results per condition, lab and band of the expert total."""
    bands = expert_quartiles(expert_totals, results["essay_id"].unique())
    df = results.join(bands, on="essay_id")
    df["expert_band"] = df["expert_band"].fillna("no expert grade")
    out = (
        df.groupby(["model", "condition_id", "lab_label", "expert_band"])
        .agg(n_results=("parse_ok", "size"),
             n_failed=("parse_ok", lambda s: int((~s.astype(bool)).sum())))
        .reset_index()
    )
    out["failure_rate"] = out["n_failed"] / out["n_results"]
    return out
