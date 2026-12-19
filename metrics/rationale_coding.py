"""Sample, blinded coding sheet and figures of the rationale coding (SRQ2).

Open item 299. Implements ``docs/rationale_coding_scheme.md`` (decision log
entry of 2026-11-14), Sections 5 to 7, with the clarifications recorded
there under "Changes" on 2026-11-15 and the changes of 2026-11-18 (decision
log entry of that date). Five commands:

    export    draws the sample and writes the coding sheet and the key file;
              with --model, only the units of one model
    control   draws the control sample from the coding sheet and the key and
              writes the control sheet and its key (2026-11-18)
    evaluate  compares the student's codes on the control sheet with the
              codes of the language model, decides acceptance per code and
              writes the shares per condition (2026-11-18)
    recode    writes the sheet of the repeated coding (10 % of the units);
              dropped on 2026-11-18, kept for the earlier procedure
    report    validates the codes, joins the key and writes the shares per
              condition and the agreement between the two codings; earlier
              procedure, superseded by evaluate

Control sample (Section 6 as changed on 2026-11-18): the units are grouped
by condition and submission into cells, which are sorted. A generator with
seed 44 draws one unit per cell from the units of the cell sorted by
identifier, then draws one unit at a time without replacement from the
remaining units with level descriptors sorted by identifier, until the
control sample holds 22 such units. The control units are permuted by the
same generator and receive the identifiers K001 onwards.

Acceptance (Section 6, point 5, restated on 2026-11-19): per code, a
disagreement is a control unit on which the student's code differs from the
code of the language model, or on which the language model returned no valid
codes. L counts only units with level descriptors. A code is accepted if the
exact one-sided 95 % upper bound of its error rate is at most 10 %, for L at
most 20 %. The evaluation also writes the cross-table per code, the
disagreements per condition and the agreement between the two runs of the
language model.

Sample (Section 5): one submission per combination of term and lab, drawn
from the submissions in Set A of every model and, for the labs of the RAG
conditions, also in Set B of every model with RAG conditions. The
combinations are sorted by term and lab. One generator with seed 42 first
draws one of the sorted submissions of each combination and then, in the
same order, one repetition per drawn submission. Every criterion of every
condition of a drawn submission and repetition is one unit.

Sheet (Section 6): the units are sorted by condition, submission and
criterion and then permuted by a second generator with seed 42. The unit
identifier is the position in the permuted sheet. Model, architecture, RAG
state, submission and repetition stand in the key file only. Agent labels of
multi-agent rationales are removed, and the joined parts are separated by a
blank line.

Only counts are printed. The sheets contain rationales, which quote the
submissions, so they are written below ``results/`` (not versioned).

STRICT LAYER SEPARATION: reads only the files under ``results/`` and the
rubric files; no import from the grading code.

Usage:
    python metrics/rationale_coding.py export results/main_v2
    python metrics/rationale_coding.py export results/main_v2 \
        --model Qwen/Qwen3.8-27B --expected-units 378 \
        --out-dir results/main_v2/coding_qwen
    python metrics/rationale_coding.py control results/main_v2/coding_qwen
    python metrics/rationale_coding.py evaluate results/main_v2/coding_qwen
    python metrics/rationale_coding.py rare-units results/main_v2/coding_qwen
    python metrics/rationale_coding.py recode results/main_v2/coding
    python metrics/rationale_coding.py report results/main_v2/coding
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:  # run as a script: python metrics/rationale_coding.py ...
    import analysis_sets as sets
    import compute_metrics as cm
    import stats as st
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import compute_metrics as cm
    from metrics import stats as st

SAMPLE_SEED = 42
ORDER_SEED = 42
RECODE_SEED = 43
RECODE_SHARE = 0.10
CONTROL_SEED = 44
CONTROL_L_TARGET = 22
CONFIDENCE = 0.95
BOUND_LIMIT = {"C": 0.10, "L": 0.20, "E": 0.10, "S": 0.10, "W": 0.10, "I": 0.10}
CODES = ("C", "L", "E", "S", "W", "I")
NOT_APPLICABLE = "n/a"
SHEET, KEY = "coding_sheet.xlsx", "coding_key.csv"
RECODE_SHEET, RECODE_KEY = "coding_sheet_recode.xlsx", "coding_key_recode.csv"
SHARES, AGREEMENT = "rationale_coding_shares.csv", "rationale_coding_agreement.csv"
CONTROL_SHEET, CONTROL_KEY = "control_sheet.xlsx", "control_key.csv"
LLM_CODES, LLM_CODES_RUN2 = "llm_codes.csv", "llm_codes_run2.csv"
BY_CONDITION = "rationale_coding_disagreements_by_condition.csv"
RUN_AGREEMENT = "rationale_coding_run_agreement.csv"
ACCEPTANCE = "rationale_coding_acceptance.csv"
CONTROL_SHARES = "rationale_coding_shares_by_condition.csv"
VERIFY_SEED = 45                                              # change of 2026-11-22
RARE = {"C": 0, "L": 0, "E": 0, "S": 0, "W": 1, "I": 0}
VERIFY_SHEET, VERIFY_KEY = "verification_sheet.xlsx", "verification_key.csv"
VERIFY_CODES = "verification_codes.csv"
VERIFICATION = "rationale_coding_verification.csv"
RARE_UNITS = "rationale_coding_rare_units.csv"                # open item 335
SHEET_COLUMNS = ["unit_id", "term", "lab_label", "criterion_id", "criterion_name",
                 "criterion_description", "level_descriptors", "max_points", "score",
                 "rationale", *CODES, "note"]
KEY_COLUMNS = ["unit_id", "condition_id", "model", "architecture", "rag_enabled",
               "essay_id", "repetition", "term", "lab_label", "criterion_id"]
EXCEL_CELL_LIMIT = 32_767


# ---------------------------------------------------------------------------
# Sample (Section 5)
# ---------------------------------------------------------------------------

def eligible_submissions(results: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    """Sorted eligible submissions per (term, lab), combinations sorted."""
    models = sorted(results["model"].unique())
    in_all_a = None
    for model in models:
        valid = sets.set_a(results, model)[1]
        in_all_a = valid if in_all_a is None else in_all_a & valid
    in_all_b = None
    for model in models:
        b = sets.set_b(results, model)
        if b is not None:
            in_all_b = b[1] if in_all_b is None else in_all_b & b[1]
    meta = results.drop_duplicates("essay_id").assign(term=lambda d: d["term"].astype(str))
    out = {}
    for (term, lab), grp in meta.groupby(["term", "lab_label"]):
        essays = set(grp["essay_id"]) & in_all_a
        if lab in sets.RAG_LABS and in_all_b is not None:
            essays &= in_all_b
        out[(term, lab)] = sorted(essays)
    return dict(sorted(out.items()))


def draw_sample(results: pd.DataFrame, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """One submission and one repetition per combination of term and lab."""
    eligible = eligible_submissions(results)
    empty = [k for k, v in eligible.items() if not v]
    if empty:
        raise ValueError(f"no eligible submission for {empty}")
    repetitions = sorted(int(r) for r in results["repetition"].unique())
    rng = np.random.default_rng(seed)
    essays = [v[int(rng.integers(len(v)))] for v in eligible.values()]
    reps = [repetitions[int(rng.integers(len(repetitions)))] for _ in essays]
    return pd.DataFrame([{"term": term, "lab_label": lab, "essay_id": e, "repetition": r}
                         for (term, lab), e, r in zip(eligible, essays, reps)])


# ---------------------------------------------------------------------------
# Units and sheets (Section 6)
# ---------------------------------------------------------------------------

def load_rubrics(rubric_dir: str) -> dict[tuple[str, str], list[dict]]:
    rubrics = {}
    for path in sorted(Path(rubric_dir).glob("*.json")):
        rubric = json.loads(path.read_text(encoding="utf-8"))
        rubrics[(str(rubric["term"]), rubric["lab_label"])] = rubric["criteria"]
    return rubrics


def load_records(results_dir: str, sample: pd.DataFrame) -> list[dict]:
    """The result files of the drawn submissions and repetitions."""
    wanted = set(zip(sample["essay_id"], sample["repetition"]))
    records = []
    for path in sorted(Path(results_dir).glob("**/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "condition_id" in data and (data["essay_id"], data["repetition"]) in wanted:
            records.append(data)
    return records


def _rationale(record: dict, score: dict) -> str:
    """Rationale of a unit; multi-agent parts without labels, blank line between."""
    if record.get("architecture") != "multi_agent":
        return score["rationale"]
    agents = sorted((a for a in record.get("agent_scores") or []
                     if a["criterion_id"] == score["criterion_id"]
                     and a["score"] == score["score"]), key=lambda a: a["agent"])
    stored = " | ".join(f"[agent {a['agent']}] {a['rationale']}" for a in agents)
    if not agents or stored != score["rationale"]:
        raise ValueError(
            f"{record['condition_id']} {record['essay_id']} rep {record['repetition']} "
            f"{score['criterion_id']}: the stored rationale does not join the rationales "
            "of the agents whose score equals the aggregated score (K1)")
    return "\n\n".join(a["rationale"] for a in agents)


def _levels(criterion: dict) -> str:
    return "\n".join(f"{k}: {v}" for k, v in (criterion.get("level_descriptors") or {}).items())


def build_units(records: list[dict], rubrics: dict) -> pd.DataFrame:
    """One row per criterion of every record, sorted by condition, submission, criterion."""
    rows = []
    for r in records:
        if not r["parse_ok"]:
            raise ValueError(f"{r['condition_id']} {r['essay_id']} rep {r['repetition']}: "
                             "a drawn result is not valid")
        scores = {cs["criterion_id"]: cs for cs in r["criterion_scores"]}
        criteria = rubrics[(str(r["term"]), r["lab_label"])]
        if set(scores) != {c["criterion_id"] for c in criteria}:
            raise ValueError(f"{r['condition_id']} {r['essay_id']}: criteria differ from the rubric")
        for c in criteria:
            cs = scores[c["criterion_id"]]
            rows.append({
                "condition_id": r["condition_id"], "model": r["model"],
                "architecture": r["architecture"], "rag_enabled": bool(r["rag_enabled"]),
                "essay_id": r["essay_id"], "repetition": r["repetition"],
                "term": str(r["term"]), "lab_label": r["lab_label"],
                "criterion_id": c["criterion_id"], "criterion_name": c["name"],
                "criterion_description": c.get("description", ""),
                "level_descriptors": _levels(c), "max_points": c["max_points"],
                "score": cs["score"], "rationale": _rationale(r, cs)})
    units = pd.DataFrame(rows)
    return units.sort_values(["condition_id", "essay_id", "criterion_id"]).reset_index(drop=True)


def make_sheet(units: pd.DataFrame, seed: int = ORDER_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coding sheet in random order and the key file."""
    order = np.random.default_rng(seed).permutation(len(units))
    shuffled = units.iloc[order].reset_index(drop=True)
    shuffled.insert(0, "unit_id", [f"U{i + 1:04d}" for i in range(len(shuffled))])
    for code in CODES:
        shuffled[code] = ""
    shuffled.loc[shuffled["level_descriptors"] == "", "L"] = NOT_APPLICABLE
    shuffled["note"] = ""
    return shuffled[SHEET_COLUMNS].copy(), shuffled[KEY_COLUMNS].copy()


def make_recode_sheet(sheet: pd.DataFrame, seed: int = RECODE_SEED,
                      share: float = RECODE_SHARE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sheet of the repeated coding, without the first codes, and its key.

    Refuses to run while the first coding is incomplete. The units get new
    identifiers, so that the first codes cannot be looked up by identifier.
    """
    validate_codes(sheet)
    ordered = sheet.sort_values("unit_id").reset_index(drop=True)
    n = math.ceil(share * len(ordered))
    drawn = np.random.default_rng(seed).choice(len(ordered), size=n, replace=False)
    recode = ordered.iloc[drawn].reset_index(drop=True)
    recode.insert(0, "recode_id", [f"R{i + 1:03d}" for i in range(n)])
    key = recode[["recode_id", "unit_id"]].copy()
    for code in CODES:
        recode[code] = ""
    recode.loc[recode["level_descriptors"].astype(str).str.strip() == "", "L"] = NOT_APPLICABLE
    recode["note"] = ""
    return recode[["recode_id", *SHEET_COLUMNS[1:]]], key


def write_sheet(sheet: pd.DataFrame, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; a coding sheet is never overwritten")
    text = sheet.astype(str)   # every column, whatever dtype pandas gives to text
    if text.apply(lambda col: col.str.len().max()).max() > EXCEL_CELL_LIMIT:
        raise ValueError("a cell exceeds the length limit of an Excel cell")
    if text.apply(lambda col: col.str.startswith("=").any()).any():
        raise ValueError("a cell starts with '=' and would be read as a formula")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_excel(path, index=False)


def read_sheet(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, dtype=str, keep_default_na=False)


# ---------------------------------------------------------------------------
# Codes and figures (Section 7)
# ---------------------------------------------------------------------------

def _code(value) -> object:
    s = str(value).strip().lower()
    if s in ("0", "0.0"):
        return 0
    if s in ("1", "1.0"):
        return 1
    if s == NOT_APPLICABLE:
        return NOT_APPLICABLE
    return None if s == "" else "invalid"


def validate_codes(sheet: pd.DataFrame) -> pd.DataFrame:
    """Codes as integers (L: 0, 1 or "n/a"); raises on missing or invalid codes."""
    id_col = sheet.columns[0]
    out = sheet[[id_col]].copy()
    applicable = sheet["level_descriptors"].astype(str).str.strip() != ""
    problems = []
    for code in CODES:
        values = sheet[code].map(_code)
        allowed = values.isin([0, 1])
        if code == "L":
            allowed = (applicable & allowed) | (~applicable & (values == NOT_APPLICABLE))
        problems += [f"{uid}:{code}" for uid in sheet.loc[~allowed, id_col]]
        out[code] = values
    if problems:
        raise ValueError(f"{len(problems)} codes are missing or invalid, for example "
                         f"{problems[:5]}")
    out["L_applicable"] = applicable.to_numpy()
    return out


def shares(codes: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Shares per condition (Section 7 of the scheme)."""
    df = codes.merge(key, on="unit_id", how="left", validate="one_to_one")
    if df["condition_id"].isna().any() or len(df) != len(key):
        raise ValueError("coding sheet and key file do not hold the same units")
    rows = []
    for cid, g in df.groupby("condition_id"):
        lvl = g[g["L_applicable"]]
        l_ok = (~g["L_applicable"]) | (g["L"] == 1)
        full = (g["C"] == 1) & (g["E"] == 1) & (g["S"] == 1) & l_ok
        rows.append({
            "condition_id": cid, "model": g["model"].iloc[0],
            "architecture": g["architecture"].iloc[0], "rag_enabled": g["rag_enabled"].iloc[0],
            "n_units": len(g), "n_submissions": g["essay_id"].nunique(),
            "share_C": (g["C"] == 1).mean(),
            "n_units_L_applicable": len(lvl),
            "share_L": (lvl["L"] == 1).mean() if len(lvl) else float("nan"),
            "share_E": (g["E"] == 1).mean(), "share_S": (g["S"] == 1).mean(),
            "share_fully_traceable": full.mean(), "share_W": (g["W"] == 1).mean()})
    return pd.DataFrame(rows)


def coding_agreement(first: pd.DataFrame, second: pd.DataFrame,
                     recode_key: pd.DataFrame) -> pd.DataFrame:
    """Cohen's Kappa and percentage agreement per code between the two codings."""
    pairs = (second.merge(recode_key, on="recode_id", validate="one_to_one")
             .merge(first, on="unit_id", suffixes=("_second", "_first"), validate="one_to_one"))
    if len(pairs) != len(second):
        raise ValueError("the repeated coding holds units that the first coding lacks")
    rows = []
    for code in CODES:
        g = pairs[pairs["L_applicable_first"]] if code == "L" else pairs
        a = g[f"{code}_first"].to_numpy(dtype=np.int64)
        b = g[f"{code}_second"].to_numpy(dtype=np.int64)
        kappa = (st.pooled_kappa(b, a, np.zeros(len(a), dtype=np.int64))
                 if len(a) else float("nan"))
        rows.append({"code": code, "n_units": len(a),
                     "percentage_agreement": float(np.mean(a == b)) if len(a) else float("nan"),
                     "CohensKappa": kappa})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Control sample and acceptance (Section 6 as changed on 2026-11-18)
# ---------------------------------------------------------------------------

def _applicable(sheet: pd.DataFrame) -> pd.Series:
    return sheet["level_descriptors"].astype(str).str.strip() != ""


def draw_control(sheet: pd.DataFrame, key: pd.DataFrame, seed: int = CONTROL_SEED,
                 l_target: int = CONTROL_L_TARGET) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Control sheet (codes empty) and control key, drawn as the scheme states."""
    df = key[["unit_id", "condition_id", "essay_id"]].merge(
        sheet.assign(_L=_applicable(sheet))[["unit_id", "_L"]], on="unit_id",
        how="inner", validate="one_to_one")
    if len(df) != len(sheet) or len(df) != len(key):
        raise ValueError("coding sheet and key file do not hold the same units")
    rng = np.random.default_rng(seed)
    drawn = []
    for _, cell in df.sort_values(["condition_id", "essay_id", "unit_id"]).groupby(
            ["condition_id", "essay_id"], sort=True):
        ids = sorted(cell["unit_id"])
        drawn.append(ids[int(rng.integers(len(ids)))])
    applicable = set(df.loc[df["_L"], "unit_id"])
    remaining = sorted(applicable - set(drawn))
    while sum(u in applicable for u in drawn) < l_target:
        if not remaining:
            raise ValueError(f"fewer than {l_target} units with level descriptors")
        drawn.append(remaining.pop(int(rng.integers(len(remaining)))))
    order = rng.permutation(len(drawn))
    chosen = [drawn[i] for i in order]
    control = sheet.set_index("unit_id").loc[chosen].reset_index()
    control.insert(0, "control_id", [f"K{i + 1:03d}" for i in range(len(control))])
    ckey = control[["control_id", "unit_id"]].copy()
    for code in CODES:
        control[code] = ""
    control.loc[~_applicable(control), "L"] = NOT_APPLICABLE
    control["note"] = ""
    return control[["control_id", *SHEET_COLUMNS[1:]]], ckey


def upper_bound(n: int, disagreements: int, confidence: float = CONFIDENCE) -> float:
    """Exact one-sided upper confidence bound of a binomial proportion."""
    if n == 0:
        return float("nan")
    if disagreements >= n:
        return 1.0
    alpha = 1 - confidence

    def cdf(p: float) -> float:
        return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k)
                   for k in range(disagreements + 1))

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > alpha else (lo, mid)
    return hi


def read_llm_codes(path: Path, sheet: pd.DataFrame) -> pd.DataFrame:
    """Codes of the language model; units without valid codes keep empty codes."""
    llm = pd.read_csv(path, dtype=str, keep_default_na=False)
    if set(llm["unit_id"]) != set(sheet["unit_id"]) or not llm["unit_id"].is_unique:
        raise ValueError("the codes of the language model do not cover the coding sheet")
    out = llm[["unit_id"]].copy()
    valid = llm["valid"].str.lower() == "true"
    for code in CODES:
        out[code] = llm[code].map(_code).where(valid, None)
    out["llm_valid"] = valid.to_numpy()
    return out


def _pairs(control: pd.DataFrame, ckey: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    pairs = (control.merge(ckey, on="control_id", validate="one_to_one")
             .merge(llm, on="unit_id", suffixes=("_student", "_llm"), validate="one_to_one"))
    if len(pairs) != len(control):
        raise ValueError("control sheet, control key and codes do not match")
    return pairs


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    if not len(a):
        return float("nan")
    return st.pooled_kappa(b.astype(np.int64), a.astype(np.int64),
                           np.zeros(len(a), dtype=np.int64))


def acceptance(control: pd.DataFrame, ckey: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    """Disagreements, upper bound, acceptance, agreement and cross-table per code."""
    pairs = _pairs(control, ckey, llm)
    rows = []
    for code in CODES:
        g = pairs[pairs["L_applicable"]] if code == "L" else pairs
        student, model = g[f"{code}_student"].to_numpy(), g[f"{code}_llm"].to_numpy()
        present = g["llm_valid"].to_numpy()
        agree = present & (student == model)
        n, d = len(g), int((~agree).sum())
        bound = upper_bound(n, d)
        s1, m1 = (student == 1), present & (model == 1)
        m0 = present & (model == 0)
        rows.append({"code": code, "n_units": n, "n_without_llm_codes": int((~present).sum()),
                     "disagreements": d, "upper_bound_error_rate": bound,
                     "bound_limit": BOUND_LIMIT[code],
                     "accepted": bool(n) and bound <= BOUND_LIMIT[code],
                     "percentage_agreement": float(agree.mean()) if n else float("nan"),
                     "CohensKappa": _kappa(student[present], model[present]),
                     "n_student_1": int(s1.sum()),
                     "student1_llm1": int((s1 & m1).sum()), "student1_llm0": int((s1 & m0).sum()),
                     "student0_llm1": int((~s1 & m1).sum()), "student0_llm0": int((~s1 & m0).sum()),
                     "detection_checkable": bool(s1.any() and (~s1).any())})
    return pd.DataFrame(rows)


def disagreements_by_condition(control: pd.DataFrame, ckey: pd.DataFrame, llm: pd.DataFrame,
                               key: pd.DataFrame) -> pd.DataFrame:
    """Control units and disagreements per code and condition (descriptive)."""
    pairs = _pairs(control, ckey, llm).merge(
        key[["unit_id", "condition_id"]], on="unit_id", validate="one_to_one")
    rows = []
    for code in CODES:
        g = pairs[pairs["L_applicable"]] if code == "L" else pairs
        agree = g["llm_valid"] & (g[f"{code}_student"] == g[f"{code}_llm"])
        for cid, idx in g.groupby("condition_id").groups.items():
            rows.append({"condition_id": cid, "code": code, "n_units": len(idx),
                         "disagreements": int((~agree.loc[idx]).sum())})
    return pd.DataFrame(rows)


def run_agreement(first: pd.DataFrame, second: pd.DataFrame,
                  sheet: pd.DataFrame) -> pd.DataFrame:
    """Agreement between the two runs of the language model per code, on all units."""
    pairs = first.merge(second, on="unit_id", suffixes=("_1", "_2"), validate="one_to_one")
    if len(pairs) != len(first):
        raise ValueError("the two runs do not hold the same units")
    pairs = pairs.merge(sheet.assign(L_applicable=_applicable(sheet))[["unit_id", "L_applicable"]],
                        on="unit_id", validate="one_to_one")
    both = pairs["llm_valid_1"] & pairs["llm_valid_2"]
    rows = []
    for code in CODES:
        g = pairs[pairs["L_applicable"]] if code == "L" else pairs
        ok = both.loc[g.index]
        a, b = g.loc[ok, f"{code}_1"].to_numpy(), g.loc[ok, f"{code}_2"].to_numpy()
        rows.append({"code": code, "n_units": len(g),
                     "n_without_valid_codes_in_a_run": int((~ok).sum()),
                     "percentage_agreement": float(np.mean(a == b)) if len(a) else float("nan"),
                     "CohensKappa": _kappa(a, b)})
    return pd.DataFrame(rows)


def shares_by_source(llm: pd.DataFrame, control: pd.DataFrame, ckey: pd.DataFrame,
                     key: pd.DataFrame, sheet: pd.DataFrame,
                     accepted: dict[str, bool]) -> pd.DataFrame:
    """Shares per condition and code; LLM codes for accepted codes, else control units."""
    meta = key.merge(sheet.assign(L_applicable=_applicable(sheet))[["unit_id", "L_applicable"]],
                     on="unit_id", validate="one_to_one")
    from_llm = meta.merge(llm.drop(columns="L_applicable", errors="ignore"),
                          on="unit_id", validate="one_to_one")
    from_ctl = meta.merge(control.merge(ckey, on="control_id").drop(
        columns=["control_id", "L_applicable"]), on="unit_id", validate="one_to_one")
    full_ok = all(accepted[c] for c in ("C", "E", "S", "L"))
    rows = []
    for name in (*CODES, "fully_traceable"):
        use_llm = full_ok if name == "fully_traceable" else accepted[name]
        df = from_llm[from_llm["llm_valid"]] if use_llm else from_ctl
        for cid, g in df.groupby("condition_id"):
            if name == "L":
                g = g[g["L_applicable"]]
                hit = g["L"] == 1
            elif name == "fully_traceable":
                hit = ((g["C"] == 1) & (g["E"] == 1) & (g["S"] == 1)
                       & ((~g["L_applicable"]) | (g["L"] == 1)))
            else:
                hit = g[name] == 1
            rows.append({"condition_id": cid, "architecture": g["architecture"].iloc[0]
                         if len(g) else "", "rag_enabled": g["rag_enabled"].iloc[0]
                         if len(g) else "", "code": name,
                         "source": "language model" if use_llm else "control sample",
                         "n_units": len(g), "n_submissions": g["essay_id"].nunique(),
                         "share": float(hit.mean()) if len(g) else float("nan")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _rare_mask(llm: pd.DataFrame) -> pd.Series:
    return pd.concat([llm[code] == value for code, value in RARE.items()], axis=1).any(axis=1)


def draw_verification(sheet: pd.DataFrame, ckey: pd.DataFrame, llm: pd.DataFrame,
                      seed: int = VERIFY_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check sheet and key of the rare values (decision log 2026-11-22).

    The units outside the control on which the first run assigned a rare value
    are mixed with as many filler units, drawn without replacement from the units
    outside the control without any rare value, sorted by identifier. The same
    generator permutes all units. The sheet does not mark the flagged units.
    """
    valid = llm[llm["llm_valid"]]
    rare = _rare_mask(valid)
    control_ids = set(ckey["unit_id"])
    flagged = sorted(set(valid.loc[rare, "unit_id"]) - control_ids)
    pool = sorted(set(valid.loc[~rare, "unit_id"]) - control_ids)
    if len(pool) < len(flagged):
        raise ValueError("fewer filler units than flagged units")
    rng = np.random.default_rng(seed)
    fillers = [pool[i] for i in rng.choice(len(pool), size=len(flagged), replace=False)]
    units = flagged + fillers
    chosen = [units[i] for i in rng.permutation(len(units))]
    check = sheet.set_index("unit_id").loc[chosen].reset_index()
    check.insert(0, "verification_id", [f"V{i + 1:02d}" for i in range(len(check))])
    vkey = check[["verification_id", "unit_id"]].copy()
    vkey["flagged"] = vkey["unit_id"].isin(flagged)
    for code in CODES:
        check[code] = ""
    check.loc[~_applicable(check), "L"] = NOT_APPLICABLE
    check["note"] = ""
    return check[["verification_id", *SHEET_COLUMNS[1:]]], vkey


def verification(check: pd.DataFrame, vkey: pd.DataFrame, control: pd.DataFrame,
                 ckey: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    """Per code: rare values of the language model and how many the student confirms."""
    vk = vkey.assign(flagged=vkey["flagged"].astype(str).str.lower() == "true")
    pairs = (check.merge(vk, on="verification_id", validate="one_to_one")
             .merge(llm, on="unit_id", suffixes=("_student", "_llm"), validate="one_to_one"))
    if len(pairs) != len(check):
        raise ValueError("check sheet, check key and codes do not match")
    ctrl = _pairs(control, ckey, llm)
    flagged, fillers = pairs[pairs["flagged"]], pairs[~pairs["flagged"]]
    rows = []
    for code, value in RARE.items():
        out_rare = flagged[f"{code}_llm"] == value
        in_rare = ctrl[f"{code}_llm"] == value
        applicable = fillers[f"{code}_student"] != NOT_APPLICABLE
        rows.append({
            "code": code, "rare_value": value,
            "llm_rare_outside_control": int(out_rare.sum()),
            "confirmed_outside_control": int((out_rare & (flagged[f"{code}_student"] == value)).sum()),
            "llm_rare_in_control": int(in_rare.sum()),
            "confirmed_in_control": int((in_rare & (ctrl[f"{code}_student"] == value)).sum()),
            "filler_units": int(applicable.sum()),
            "student_rare_in_fillers": int((applicable & (fillers[f"{code}_student"] == value)).sum()),
        })
    df = pd.DataFrame(rows)
    df["llm_rare_total"] = df["llm_rare_outside_control"] + df["llm_rare_in_control"]
    df["confirmed_total"] = df["confirmed_outside_control"] + df["confirmed_in_control"]
    return df


def rare_units(check: pd.DataFrame, vkey: pd.DataFrame, control: pd.DataFrame,
               ckey: pd.DataFrame, llm: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Every unit with a rare value of the language model (open item 335).

    One row per unit on which the language model assigned at least one rare
    value (RARE). The row names the condition, the rubric (term and lab) and
    the criterion from the key file, the codes of the language model and of
    the student, the rare codes and those of them that the student confirms.
    The student's codes come from the control sheet or, for units outside the
    control, from the check sheet of the rare values (decision log 2026-11-22).
    Contains identifiers and codes only, no rationale.
    """
    valid = llm[llm["llm_valid"]]
    flagged = valid.loc[_rare_mask(valid), "unit_id"]
    student_ctrl = control.merge(ckey, on="control_id", validate="one_to_one")
    student_ctrl = student_ctrl.assign(source="control")[["unit_id", "source", *CODES]]
    vk = vkey.assign(flagged=vkey["flagged"].astype(str).str.lower() == "true")
    student_ver = check.merge(vk, on="verification_id", validate="one_to_one")
    student_ver = student_ver[student_ver["flagged"]].assign(source="verification")
    student = pd.concat([student_ctrl, student_ver[["unit_id", "source", *CODES]]],
                        ignore_index=True)
    rows = (pd.DataFrame({"unit_id": flagged})
            .merge(key[["unit_id", "condition_id", "architecture", "rag_enabled", "term",
                        "lab_label", "criterion_id", "essay_id", "repetition"]],
                   on="unit_id", how="left", validate="one_to_one")
            .merge(llm[["unit_id", *CODES]], on="unit_id", validate="one_to_one")
            .merge(student.rename(columns={c: f"{c}_student" for c in CODES}),
                   on="unit_id", how="left", validate="one_to_one")
            .rename(columns={c: f"{c}_llm" for c in CODES}))
    if rows["source"].isna().any():
        raise ValueError("a unit with a rare value has no student code")

    def _rare(r, confirmed):
        return "; ".join(f"{c}={v}" for c, v in RARE.items()
                         if r[f"{c}_llm"] == v and (not confirmed or r[f"{c}_student"] == v))

    rows["rare_codes"] = rows.apply(lambda r: _rare(r, False), axis=1)
    rows["confirmed_codes"] = rows.apply(lambda r: _rare(r, True), axis=1)
    order = ["unit_id", "source", "condition_id", "architecture", "rag_enabled", "term",
             "lab_label", "criterion_id", "essay_id", "repetition", "rare_codes",
             "confirmed_codes", *[f"{c}_llm" for c in CODES], *[f"{c}_student" for c in CODES]]
    return rows[order].sort_values(["condition_id", "term", "lab_label", "criterion_id",
                                    "unit_id"]).reset_index(drop=True)


def _export(args) -> None:
    results = cm.load_results(args.results_dir)
    sets.check_columns(results)
    sample = draw_sample(results)
    units = build_units(load_records(args.results_dir, sample), load_rubrics(args.rubric_dir))
    if args.model:
        units = units[units["model"] == args.model].reset_index(drop=True)
        if units.empty:
            raise ValueError(f"no unit of model {args.model!r}")
    if args.expected_units and len(units) != args.expected_units:
        raise ValueError(f"{len(units)} units instead of the {args.expected_units} "
                         "that the scheme states")
    sheet, key = make_sheet(units)
    out = Path(args.out_dir or Path(args.results_dir) / "coding")
    if (out / KEY).exists():
        raise FileExistsError(f"{out / KEY} exists; a key file is never overwritten")
    write_sheet(sheet, out / SHEET)
    key.to_csv(out / KEY, index=False)
    print(f"wrote {out / SHEET} ({len(sheet)} units) and {out / KEY}")


def _control(args) -> None:
    out = Path(args.coding_dir)
    sheet = read_sheet(out / SHEET)
    key = pd.read_csv(out / KEY, dtype=str, keep_default_na=False)
    control, ckey = draw_control(sheet, key, CONTROL_SEED, CONTROL_L_TARGET)
    if (out / CONTROL_KEY).exists():
        raise FileExistsError(f"{out / CONTROL_KEY} exists; a key file is never overwritten")
    write_sheet(control, out / CONTROL_SHEET)
    ckey.to_csv(out / CONTROL_KEY, index=False)
    n_l = int((control["L"] != NOT_APPLICABLE).sum())
    print(f"wrote {out / CONTROL_SHEET} ({len(control)} units, {n_l} with level "
          f"descriptors) and {out / CONTROL_KEY}")


def _evaluate(args) -> None:
    out = Path(args.coding_dir)
    sheet = read_sheet(out / SHEET)
    control = validate_codes(read_sheet(out / CONTROL_SHEET))   # control complete
    ckey = pd.read_csv(out / CONTROL_KEY, dtype=str)
    key = pd.read_csv(out / KEY, dtype={"term": str})
    llm = read_llm_codes(out / LLM_CODES, sheet)
    llm2 = read_llm_codes(out / LLM_CODES_RUN2, sheet)        # second run, 2026-11-19
    acc = acceptance(control, ckey, llm)
    accepted = dict(zip(acc["code"], acc["accepted"]))
    tables = {ACCEPTANCE: acc,
              CONTROL_SHARES: shares_by_source(llm, control, ckey, key, sheet, accepted),
              BY_CONDITION: disagreements_by_condition(control, ckey, llm, key),
              RUN_AGREEMENT: run_agreement(llm, llm2, sheet)}
    for name, df in tables.items():
        df.to_csv(out / name, index=False)
        print(f"wrote {out / name} ({len(df)} rows)")
    print("accepted codes:", ", ".join(c for c, a in accepted.items() if a) or "none")
    print("rejected codes:", ", ".join(c for c, a in accepted.items() if not a) or "none")
    print(f"units without codes of the language model: {int((~llm['llm_valid']).sum())}")


def _recode(args) -> None:
    out = Path(args.coding_dir)
    recode, key = make_recode_sheet(read_sheet(out / SHEET))
    if (out / RECODE_KEY).exists():
        raise FileExistsError(f"{out / RECODE_KEY} exists; a key file is never overwritten")
    write_sheet(recode, out / RECODE_SHEET)
    key.to_csv(out / RECODE_KEY, index=False)
    print(f"wrote {out / RECODE_SHEET} ({len(recode)} units) and {out / RECODE_KEY}")


def _report(args) -> None:
    out = Path(args.coding_dir)
    first = validate_codes(read_sheet(out / SHEET))
    second = validate_codes(read_sheet(out / RECODE_SHEET))   # both codings complete
    key = pd.read_csv(out / KEY, dtype={"term": str})
    tables = {SHARES: shares(first, key),
              AGREEMENT: coding_agreement(first, second, pd.read_csv(out / RECODE_KEY))}
    for name, df in tables.items():
        df.to_csv(out / name, index=False)
        print(f"wrote {out / name} ({len(df)} rows)")


def _verify(args) -> None:
    out = Path(args.coding_dir)
    sheet = read_sheet(out / SHEET)
    ckey = pd.read_csv(out / CONTROL_KEY, dtype=str)
    llm = read_llm_codes(out / LLM_CODES, sheet)
    check, vkey = draw_verification(sheet, ckey, llm)
    if (out / VERIFY_KEY).exists():
        raise FileExistsError(f"{out / VERIFY_KEY} exists; a key file is never overwritten")
    write_sheet(check, out / VERIFY_SHEET)
    vkey.to_csv(out / VERIFY_KEY, index=False)
    print(f"wrote {out / VERIFY_SHEET} ({len(check)} units) and {out / VERIFY_KEY}")


def _verify_evaluate(args) -> None:
    out = Path(args.coding_dir)
    sheet = read_sheet(out / SHEET)
    check = validate_codes(read_sheet(out / VERIFY_SHEET))   # check complete
    control = validate_codes(read_sheet(out / CONTROL_SHEET))
    table = verification(check, pd.read_csv(out / VERIFY_KEY, dtype=str), control,
                         pd.read_csv(out / CONTROL_KEY, dtype=str),
                         read_llm_codes(out / LLM_CODES, sheet))
    table.to_csv(out / VERIFICATION, index=False)
    print(f"wrote {out / VERIFICATION} ({len(table)} rows)")


def _rare_units(args) -> None:
    out = Path(args.coding_dir)
    sheet = read_sheet(out / SHEET)
    table = rare_units(validate_codes(read_sheet(out / VERIFY_SHEET)),
                       pd.read_csv(out / VERIFY_KEY, dtype=str),
                       validate_codes(read_sheet(out / CONTROL_SHEET)),
                       pd.read_csv(out / CONTROL_KEY, dtype=str),
                       read_llm_codes(out / LLM_CODES, sheet),
                       pd.read_csv(out / KEY, dtype=str))
    table.to_csv(out / RARE_UNITS, index=False)
    print(f"wrote {out / RARE_UNITS} ({len(table)} units)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="draw the sample, write coding sheet and key file")
    e.add_argument("results_dir")
    e.add_argument("--rubric-dir", default="rubric")
    e.add_argument("--out-dir", default=None, help="default: <results_dir>/coding")
    e.add_argument("--expected-units", type=int, default=924,
                   help="number of units stated in the scheme; 0 disables the check")
    e.add_argument("--model", default=None,
                   help="export only the units of this model (change of 2026-11-18)")
    e.set_defaults(run=_export)
    for name, run, text in (("control", _control, "draw the control sample"),
                            ("evaluate", _evaluate,
                             "acceptance per code and shares (change of 2026-11-18)"),
                            ("recode", _recode, "write the sheet of the repeated coding"),
                            ("report", _report, "write shares and coding agreement"),
                            ("verify", _verify,
                             "write the check sheet of the rare values (change of 2026-11-22)"),
                            ("verify-evaluate", _verify_evaluate,
                             "count the confirmed rare values (change of 2026-11-22)"),
                            ("rare-units", _rare_units,
                             "list every unit with a rare value (open item 335)")):
        s = sub.add_parser(name, help=text)
        s.add_argument("coding_dir")
        s.set_defaults(run=run)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
