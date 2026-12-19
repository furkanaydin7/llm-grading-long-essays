"""Unit tests for metrics/rationale_coding.py (open item 299).

Synthetic result files and rubrics; no result files of the main runs, no
rationale of the main runs, no model calls.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import rationale_coding as rc  # noqa: E402  (metrics/ is not a package)

REPS = (1, 2)
LAB = {"g": ("26FS", "GRC"), "i": ("25FS", "IAM")}
ESSAYS = ["g1", "g2", "g3", "i1", "i2"]
RUBRICS = {
    ("26FS", "GRC"): [
        {"criterion_id": "C01", "name": "Risks", "description": "Names three risks.",
         "max_points": 2, "level_descriptors": {"2": "three risks", "0": "fewer"}},
        {"criterion_id": "C02", "name": "Controls", "description": "Maps controls.",
         "max_points": 5, "level_descriptors": {}}],
    ("25FS", "IAM"): [
        {"criterion_id": "C01", "name": "Roles", "description": "Defines roles.",
         "max_points": 4, "level_descriptors": {}}],
}
ARCH = {"sp": "single_pass", "cbc": "criterion_by_criterion", "ma": "multi_agent"}
# m1 has the RAG conditions. Invalid results: g1 leaves Set A of m2, g2 leaves Set B of m1.
FAILED = {("ma_m2", "g1", 2), ("sp_rag_m1", "g2", 1)}


def _record(cid, model, arch, rag, essay, rep):
    term, lab = LAB[essay[0]]
    ok = (cid, essay, rep) not in FAILED
    scores, agents = [], []
    for c in RUBRICS[(term, lab)]:
        text = f"rationale {cid} {essay} {c['criterion_id']} r{rep}"
        if arch == "multi_agent":
            votes = {1: 1, 2: 1, 3: 0}                    # agent 3 dissents
            agents += [{"agent": n, "criterion_id": c["criterion_id"], "score": s,
                        "rationale": f"{text} a{n}"} for n, s in votes.items()]
            text = f"[agent 1] {text} a1 | [agent 2] {text} a2"
        scores.append({"criterion_id": c["criterion_id"], "score": 1, "rationale": text})
    return {"condition_id": cid, "model": model, "architecture": arch, "rag_enabled": rag,
            "essay_id": essay, "term": term, "lab_label": lab, "repetition": rep,
            "parse_ok": ok, "total_score": len(scores) if ok else None,
            "criterion_scores": scores if ok else [], "agent_scores": agents}


@pytest.fixture()
def results_dir(tmp_path):
    for model in ("m1", "m2"):
        for short, arch in ARCH.items():
            for rag in ((False, True) if model == "m1" else (False,)):
                cid = f"{short}{'_rag' if rag else ''}_{model}"
                for essay in ESSAYS:
                    if rag and LAB[essay[0]][1] != "GRC":
                        continue
                    for rep in REPS:
                        path = tmp_path / "results" / cid / f"{essay}__rep{rep:02d}.json"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(_record(cid, model, arch, rag, essay, rep)),
                                        encoding="utf-8")
    rubric_dir = tmp_path / "rubric"
    rubric_dir.mkdir()
    for (term, lab), criteria in RUBRICS.items():
        (rubric_dir / f"{term}_{lab}.json").write_text(
            json.dumps({"term": term, "lab_label": lab, "criteria": criteria}), encoding="utf-8")
    return tmp_path


def _units(root):
    results = rc.cm.load_results(str(root / "results"))
    sample = rc.draw_sample(results)
    records = rc.load_records(str(root / "results"), sample)
    return results, sample, rc.build_units(records, rc.load_rubrics(str(root / "rubric")))


def test_eligibility_requires_set_a_of_every_model_and_set_b_in_the_rag_labs(results_dir):
    results = rc.cm.load_results(str(results_dir / "results"))
    eligible = rc.eligible_submissions(results)
    assert list(eligible) == [("25FS", "IAM"), ("26FS", "GRC")]
    assert eligible[("25FS", "IAM")] == ["i1", "i2"]
    assert eligible[("26FS", "GRC")] == ["g3"]


def test_sample_draws_all_submissions_first_and_then_the_repetitions(results_dir):
    results, sample, _ = _units(results_dir)
    rng = np.random.default_rng(42)
    essays = [["i1", "i2"][int(rng.integers(2))], ["g3"][int(rng.integers(1))]]
    reps = [list(REPS)[int(rng.integers(2))] for _ in essays]
    assert list(sample["essay_id"]) == essays
    assert list(sample["repetition"]) == reps
    assert rc.draw_sample(results).equals(sample)


def test_no_eligible_submission_raises(results_dir):
    results = rc.cm.load_results(str(results_dir / "results"))
    results.loc[(results["essay_id"] == "g3") & (results["condition_id"] == "sp_m1"),
                "parse_ok"] = False
    with pytest.raises(ValueError, match="no eligible"):
        rc.draw_sample(results)


def test_units_cover_every_criterion_of_every_condition(results_dir):
    _, _, units = _units(results_dir)
    assert len(units) == 1 * 6 + 2 * (6 + 3)      # IAM baseline; GRC baseline and RAG
    assert units.groupby("condition_id").size().to_dict()["sp_rag_m1"] == 2
    ma = units[units["architecture"] == "multi_agent"]["rationale"]
    assert not ma.str.contains("[agent", regex=False).any()
    assert ma.str.contains(" a1\n\nrationale ").all() and not ma.str.contains(" a3").any()


def test_a_stored_rationale_that_breaks_the_rule_is_rejected(results_dir):
    record = _record("ma_m1", "m1", "multi_agent", False, "i1", 1)
    record["criterion_scores"][0]["rationale"] += " | [agent 3] other"
    with pytest.raises(ValueError, match="K1"):
        rc.build_units([record], RUBRICS)


def test_sheet_hides_the_condition_and_key_holds_it(results_dir):
    _, _, units = _units(results_dir)
    sheet, key = rc.make_sheet(units)
    assert list(sheet.columns) == rc.SHEET_COLUMNS and list(key.columns) == rc.KEY_COLUMNS
    hidden = {"condition_id", "model", "architecture", "rag_enabled", "essay_id", "repetition"}
    assert not hidden & set(sheet.columns)
    assert list(sheet["unit_id"]) == [f"U{i:04d}" for i in range(1, 25)]
    assert list(key["unit_id"]) == list(sheet["unit_id"])
    banded = sheet["level_descriptors"] != ""
    assert banded.sum() == 9 and (sheet.loc[banded, "L"] == "").all()
    assert (sheet.loc[~banded, "L"] == "n/a").all()
    assert (sheet[["C", "E", "S", "W", "note"]] == "").all().all()
    again, _ = rc.make_sheet(units)
    assert again.equals(sheet)
    assert list(key["condition_id"]) != sorted(key["condition_id"])   # order is permuted


def _coded(sheet, flip=()):
    """Every code 1, except C = 0 on the units in ``flip``."""
    coded = sheet.copy()
    for code in rc.CODES:
        if code != "L":
            coded[code] = "1"
    coded.loc[coded["L"] != "n/a", "L"] = "1"
    coded.loc[coded.iloc[:, 0].isin(flip), "C"] = "0"
    return coded


def test_excel_round_trip_keeps_not_applicable_and_never_overwrites(results_dir):
    _, _, units = _units(results_dir)
    sheet, _ = rc.make_sheet(units)
    path = results_dir / "coding" / rc.SHEET
    rc.write_sheet(_coded(sheet), path)
    back = rc.read_sheet(path)
    assert (back["L"] == "n/a").sum() == 15
    assert len(rc.validate_codes(back)) == 24
    with pytest.raises(FileExistsError):
        rc.write_sheet(sheet, path)


def test_cells_that_excel_would_misread_are_rejected(results_dir):
    _, _, units = _units(results_dir)
    sheet, _ = rc.make_sheet(units)
    formula = sheet.copy()
    formula.loc[0, "rationale"] = "=SUM(A1)"
    with pytest.raises(ValueError, match="formula"):
        rc.write_sheet(formula, results_dir / "a.xlsx")
    long = sheet.copy()
    long.loc[0, "rationale"] = "x" * (rc.EXCEL_CELL_LIMIT + 1)
    with pytest.raises(ValueError, match="length limit"):
        rc.write_sheet(long, results_dir / "b.xlsx")


def test_validation_rejects_missing_and_invalid_codes(results_dir):
    _, _, units = _units(results_dir)
    sheet, _ = rc.make_sheet(units)
    with pytest.raises(ValueError, match="missing or invalid"):
        rc.validate_codes(sheet)
    wrong = _coded(sheet)
    wrong.loc[0, "E"] = "2"
    with pytest.raises(ValueError, match="1 codes"):
        rc.validate_codes(wrong)
    wrong = _coded(sheet)
    wrong.loc[wrong["L"] == "n/a", "L"] = "1"          # L given where it does not apply
    with pytest.raises(ValueError, match="15 codes"):
        rc.validate_codes(wrong)


def test_recode_sheet_needs_a_complete_first_coding_and_hides_the_codes(results_dir):
    _, _, units = _units(results_dir)
    sheet, _ = rc.make_sheet(units)
    with pytest.raises(ValueError):
        rc.make_recode_sheet(sheet)
    recode, key = rc.make_recode_sheet(_coded(sheet))
    assert len(recode) == 3                                   # ceil(10 % of 24)
    assert list(recode["recode_id"]) == ["R001", "R002", "R003"]
    assert "unit_id" not in recode.columns and key["unit_id"].is_unique
    assert set(recode["C"]) == {""} and set(recode["L"]) <= {"", "n/a"}
    assert rc.make_recode_sheet(_coded(sheet))[1].equals(key)


def test_shares_per_condition(results_dir):
    _, _, units = _units(results_dir)
    sheet, key = rc.make_sheet(units)
    target = key[(key["condition_id"] == "sp_m1") & (key["lab_label"] == "GRC")
                 & (key["criterion_id"] == "C01")]["unit_id"]
    out = rc.shares(rc.validate_codes(_coded(sheet, flip=set(target))), key)
    out = out.set_index("condition_id")
    sp = out.loc["sp_m1"]
    assert sp["n_units"] == 3 and sp["n_submissions"] == 2
    assert sp["share_C"] == pytest.approx(2 / 3)
    assert sp["n_units_L_applicable"] == 1 and sp["share_L"] == 1.0
    assert sp["share_fully_traceable"] == pytest.approx(2 / 3)
    assert sp["share_E"] == 1.0 and sp["share_W"] == 1.0
    assert out.loc["cbc_m2", "share_fully_traceable"] == 1.0
    assert out.loc["sp_rag_m1", "n_units"] == 2


def test_agreement_between_the_two_codings(results_dir):
    _, _, units = _units(results_dir)
    sheet, _ = rc.make_sheet(units)
    first_sheet = _coded(sheet, flip={"U0001", "U0002", "U0003", "U0004", "U0005"})
    recode, key = rc.make_recode_sheet(first_sheet)
    first = rc.validate_codes(first_sheet)
    same = recode.copy()
    # the recode sheet has no unit_id: copy the first codes through the key
    lookup = first_sheet.set_index("unit_id")
    for code in rc.CODES:
        same[code] = key["unit_id"].map(lookup[code]).to_numpy()
    out = rc.coding_agreement(first, rc.validate_codes(same), key).set_index("code")
    assert (out["percentage_agreement"].dropna() == 1.0).all()
    assert out.loc["C", "n_units"] == 3
    changed = same.copy()
    changed.loc[0, "W"] = "0"
    out = rc.coding_agreement(first, rc.validate_codes(changed), key).set_index("code")
    assert out.loc["W", "percentage_agreement"] == pytest.approx(2 / 3)
    assert out.loc["L", "n_units"] == int((same["L"] != "n/a").sum())


def test_commands_write_sheet_key_and_reports(results_dir, monkeypatch, capsys):
    res, coding = str(results_dir / "results"), results_dir / "results" / "coding"
    argv = ["rationale_coding.py", "export", res, "--rubric-dir", str(results_dir / "rubric"),
            "--expected-units", "24"]
    monkeypatch.setattr(sys, "argv", argv)
    rc.main()
    assert (coding / rc.SHEET).exists() and (coding / rc.KEY).exists()
    assert "rationale" not in capsys.readouterr().out.replace("rationale_coding", "")
    with pytest.raises(FileExistsError):
        rc.main()
    # The coding directory lies below the results directory and must not be read as results.
    assert len(rc.cm.load_results(res)) == 2 * 3 * 5 * 2 + 3 * 3 * 2
    coded = _coded(rc.read_sheet(coding / rc.SHEET))
    (coding / rc.SHEET).unlink()
    coded.to_excel(coding / rc.SHEET, index=False)
    monkeypatch.setattr(sys, "argv", ["rationale_coding.py", "recode", str(coding)])
    rc.main()
    recode = _coded(rc.read_sheet(coding / rc.RECODE_SHEET))
    (coding / rc.RECODE_SHEET).unlink()
    recode.to_excel(coding / rc.RECODE_SHEET, index=False)
    monkeypatch.setattr(sys, "argv", ["rationale_coding.py", "report", str(coding)])
    rc.main()
    shares = pd.read_csv(coding / rc.SHARES)
    assert len(shares) == 9 and (shares["share_fully_traceable"] == 1.0).all()
    assert len(pd.read_csv(coding / rc.AGREEMENT)) == len(rc.CODES)


def test_wrong_number_of_units_stops_the_export(results_dir, monkeypatch):
    argv = ["rationale_coding.py", "export", str(results_dir / "results"),
            "--rubric-dir", str(results_dir / "rubric")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="924"):
        rc.main()


# ---------------------------------------------------------------------------
# Changes of 2026-11-18: export of one model, control sample, acceptance
# ---------------------------------------------------------------------------

def _export_m1(results_dir, monkeypatch):
    res = str(results_dir / "results")
    out = results_dir / "results" / "coding_m1"
    argv = ["rationale_coding.py", "export", res, "--rubric-dir", str(results_dir / "rubric"),
            "--model", "m1", "--expected-units", "15", "--out-dir", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    rc.main()
    return out


def test_export_of_one_model_keeps_only_its_units(results_dir, monkeypatch):
    out = _export_m1(results_dir, monkeypatch)
    key = pd.read_csv(out / rc.KEY)
    assert set(key["model"]) == {"m1"} and len(key) == 15     # 1*3 + 2*(3+3)
    assert list(rc.read_sheet(out / rc.SHEET)["unit_id"]) == [f"U{i:04d}" for i in range(1, 16)]
    monkeypatch.setattr(sys, "argv", ["rationale_coding.py", "export",
                                      str(results_dir / "results"), "--model", "none",
                                      "--rubric-dir", str(results_dir / "rubric")])
    with pytest.raises(ValueError, match="no unit"):
        rc.main()


def test_control_draws_one_unit_per_cell_and_tops_up_level_descriptors(results_dir, monkeypatch):
    out = _export_m1(results_dir, monkeypatch)
    sheet = rc.read_sheet(out / rc.SHEET)
    key = pd.read_csv(out / rc.KEY, dtype=str, keep_default_na=False)
    control, ckey = rc.draw_control(sheet, key, l_target=4)
    cells = key.groupby(["condition_id", "essay_id"]).ngroups
    assert cells == 9                                         # 3 IAM + 3 GRC + 3 GRC RAG
    picked = key.set_index("unit_id").loc[ckey["unit_id"]]
    assert picked.groupby(["condition_id", "essay_id"]).ngroups == cells
    assert int((control["L"] != "n/a").sum()) >= 4
    assert ckey["unit_id"].is_unique
    assert list(control["control_id"]) == [f"K{i:03d}" for i in range(1, len(control) + 1)]
    assert "unit_id" not in control.columns and set(control["C"]) == {""}
    again = rc.draw_control(sheet, key, l_target=4)
    assert again[1].equals(ckey)
    with pytest.raises(ValueError, match="fewer than"):
        rc.draw_control(sheet, key, l_target=99)


def test_upper_bound_matches_the_binomial_values():
    assert rc.upper_bound(22, 1) == pytest.approx(0.1981, abs=1e-4)
    assert rc.upper_bound(29, 0) == pytest.approx(1 - 0.05 ** (1 / 29), abs=1e-6)
    assert rc.upper_bound(60, 1) == pytest.approx(0.0766, abs=1e-4)
    assert rc.upper_bound(5, 5) == 1.0


def _llm_file(sheet, path, invalid=(), flip=()):
    rows = []
    for _, r in sheet.iterrows():
        ok = r["unit_id"] not in invalid
        codes = {c: ("1" if ok else "") for c in rc.CODES}
        if ok and r["level_descriptors"] == "":
            codes["L"] = "n/a"
        if r["unit_id"] in flip:
            codes["E"] = "0"
        rows.append({"unit_id": r["unit_id"], **codes, "valid": ok,
                     "attempts": 1, "failure": "" if ok else "not JSON"})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_evaluate_accepts_and_rejects_per_code(results_dir, monkeypatch, capsys):
    out = _export_m1(results_dir, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["rationale_coding.py", "control", str(out)])
    monkeypatch.setattr(rc, "CONTROL_L_TARGET", 4)
    rc.main()
    control = _coded(rc.read_sheet(out / rc.CONTROL_SHEET))
    (out / rc.CONTROL_SHEET).unlink()
    control.to_excel(out / rc.CONTROL_SHEET, index=False)
    ckey = pd.read_csv(out / rc.CONTROL_KEY)
    sheet = rc.read_sheet(out / rc.SHEET)
    in_control = list(ckey["unit_id"])
    # E: two disagreements, so rejected; one unit without codes is a disagreement for all
    _llm_file(sheet, out / rc.LLM_CODES, invalid={in_control[0]},
              flip={in_control[1], in_control[2]})
    _llm_file(sheet, out / rc.LLM_CODES_RUN2, flip={in_control[1]})
    monkeypatch.setattr(rc, "BOUND_LIMIT", {c: 0.5 for c in rc.CODES})   # tiny control
    monkeypatch.setattr(sys, "argv", ["rationale_coding.py", "evaluate", str(out)])
    rc.main()
    acc = pd.read_csv(out / rc.ACCEPTANCE).set_index("code")
    assert acc.loc["E", "disagreements"] == 3 and not acc.loc["E", "accepted"]
    assert acc.loc["C", "disagreements"] == 1 and acc.loc["C", "accepted"]
    assert acc.loc["C", "n_without_llm_codes"] == 1
    sh = pd.read_csv(out / rc.CONTROL_SHARES)
    assert set(sh.loc[sh["code"] == "E", "source"]) == {"control sample"}
    assert set(sh.loc[sh["code"] == "C", "source"]) == {"language model"}
    assert set(sh.loc[sh["code"] == "fully_traceable", "source"]) == {"control sample"}
    c_rows = sh[sh["code"] == "C"]
    assert c_rows["n_units"].sum() == 15 - 1                  # the unit without codes is left out
    printed = capsys.readouterr().out
    rejected = [line for line in printed.splitlines() if line.startswith("rejected codes")][0]
    assert "E" in rejected and "C" not in rejected
    byc = pd.read_csv(out / rc.BY_CONDITION)
    e = byc[byc["code"] == "E"]
    assert e["disagreements"].sum() == 3 and e["n_units"].sum() == len(in_control)
    runs = pd.read_csv(out / rc.RUN_AGREEMENT).set_index("code")
    assert runs.loc["E", "n_without_valid_codes_in_a_run"] == 1
    assert runs.loc["E", "percentage_agreement"] == pytest.approx(13 / 14)   # in_control[2]
    assert runs.loc["C", "percentage_agreement"] == 1.0


def test_acceptance_follows_the_bound_and_reports_the_cross_table():
    n = 60
    control = pd.DataFrame({"control_id": [f"K{i:03d}" for i in range(n)],
                            **{c: [1] * 5 + [0] * (n - 5) for c in rc.CODES},
                            "L_applicable": [True] * n})
    ckey = pd.DataFrame({"control_id": control["control_id"],
                         "unit_id": [f"U{i:04d}" for i in range(n)]})
    llm = pd.DataFrame({"unit_id": ckey["unit_id"], **{c: [1] * 5 + [0] * (n - 5)
                                                         for c in rc.CODES},
                        "llm_valid": [True] * n})
    llm.loc[0, "W"] = 0                       # one missed W: bound 7.7 %, accepted
    llm.loc[[0, 1], "E"] = 0                  # two missed E: bound 10.1 %, rejected
    llm.loc[:, "I"] = 0                       # I never detected: five misses
    acc = rc.acceptance(control, ckey, llm).set_index("code")
    assert acc.loc["W", "accepted"] and not acc.loc["E", "accepted"]
    assert not acc.loc["I", "accepted"] and acc.loc["I", "student1_llm0"] == 5
    assert acc.loc["W", "student1_llm1"] == 4 and acc.loc["W", "n_student_1"] == 5
    assert acc.loc["L", "bound_limit"] == 0.20 and acc["detection_checkable"].all()
    control["S"] = 1
    llm["S"] = 1
    assert not rc.acceptance(control, ckey, llm).set_index("code").loc["S", "detection_checkable"]

def _check_inputs():
    """Twelve synthetic units, three in the control; rare values on U03, U05, U07, U11."""
    ids = [f"U{i:02d}" for i in range(1, 13)]
    sheet = pd.DataFrame({c: "x" for c in rc.SHEET_COLUMNS}, index=range(12))
    sheet["unit_id"] = ids
    sheet["level_descriptors"] = ["2: a" if i % 2 else "" for i in range(12)]
    llm = pd.DataFrame({"unit_id": ids, "C": 1, "L": 1, "E": 1, "S": 1, "W": 0, "I": 1,
                        "llm_valid": True})
    llm["L"] = llm["L"].astype(object)
    llm.loc[sheet["level_descriptors"] == "", "L"] = "n/a"
    llm.loc[2, "S"] = 0          # U03, outside the control
    llm.loc[4, "W"] = 1          # U05, outside the control
    llm.loc[6, "E"] = 0          # U07, outside the control
    llm.loc[10, "I"] = 0         # U11, in the control
    ckey = pd.DataFrame({"control_id": ["K001", "K002", "K003"], "unit_id": ["U10", "U11", "U12"]})
    return sheet, llm, ckey


def test_verification_mixes_flagged_units_with_as_many_fillers():
    sheet, llm, ckey = _check_inputs()
    check, vkey = rc.draw_verification(sheet, ckey, llm, seed=45)
    assert len(check) == 6 and list(check["verification_id"]) == [f"V{i:02d}" for i in range(1, 7)]
    assert set(vkey.loc[vkey["flagged"], "unit_id"]) == {"U03", "U05", "U07"}
    fillers = set(vkey.loc[~vkey["flagged"], "unit_id"])
    assert len(fillers) == 3 and not fillers & {"U03", "U05", "U07", "U10", "U11", "U12"}
    assert "unit_id" not in check.columns and "flagged" not in check.columns
    assert set(check["C"]) == {""}
    assert (check.loc[check["level_descriptors"] == "", "L"] == "n/a").all()
    assert rc.draw_verification(sheet, ckey, llm, seed=45)[1].equals(vkey)


def test_verification_counts_confirmed_rare_values():
    sheet, llm, ckey = _check_inputs()
    check, vkey = rc.draw_verification(sheet, ckey, llm, seed=45)
    student = check[["verification_id"]].copy()
    merged = vkey.merge(llm, on="unit_id")
    for code in rc.CODES:
        student[code] = merged[code].to_numpy()        # the student agrees everywhere ...
    u03 = vkey.index[vkey["unit_id"] == "U03"][0]
    student.loc[u03, "S"] = 1                          # ... except on the S = 0 of U03
    filler = vkey.index[~vkey["flagged"]][0]
    student.loc[filler, "E"] = 0                       # and finds one E = 0 among the fillers
    control = pd.DataFrame({"control_id": ["K001", "K002", "K003"]})
    for code in rc.CODES:
        control[code] = llm.set_index("unit_id").loc[ckey["unit_id"], code].to_numpy()
    table = rc.verification(student, vkey.astype(str), control, ckey, llm).set_index("code")
    assert table.loc["S", ["llm_rare_outside_control", "confirmed_outside_control"]].tolist() == [1, 0]
    assert table.loc["W", ["llm_rare_total", "confirmed_total"]].tolist() == [1, 1]
    assert table.loc["I", ["llm_rare_in_control", "confirmed_in_control"]].tolist() == [1, 1]
    assert table.loc["E", ["filler_units", "student_rare_in_fillers"]].tolist() == [3, 1]
    assert table.loc["C", "llm_rare_total"] == 0


def test_rare_units_lists_every_flagged_unit_with_condition_and_student_codes():
    sheet, llm, ckey = _check_inputs()
    check, vkey = rc.draw_verification(sheet, ckey, llm, seed=45)
    student = check[["verification_id"]].copy()
    merged = vkey.merge(llm, on="unit_id")
    for code in rc.CODES:
        student[code] = merged[code].to_numpy()        # the student agrees everywhere ...
    u03 = vkey.index[vkey["unit_id"] == "U03"][0]
    student.loc[u03, "S"] = 1                          # ... except on the S = 0 of U03
    control = pd.DataFrame({"control_id": ["K001", "K002", "K003"]})
    for code in rc.CODES:
        control[code] = llm.set_index("unit_id").loc[ckey["unit_id"], code].to_numpy()
    key = pd.DataFrame({"unit_id": sheet["unit_id"], "condition_id": "ma_rag_m1",
                        "architecture": "multi_agent", "rag_enabled": "True", "term": "26FS",
                        "lab_label": "GRC", "criterion_id": "C01", "essay_id": "g1",
                        "repetition": "1"})
    table = rc.rare_units(student, vkey.astype(str), control, ckey, llm, key).set_index("unit_id")
    assert set(table.index) == {"U03", "U05", "U07", "U11"}
    assert table.loc["U11", "source"] == "control"
    assert set(table.loc[["U03", "U05", "U07"], "source"]) == {"verification"}
    assert table.loc["U03", ["rare_codes", "confirmed_codes"]].tolist() == ["S=0", ""]
    assert table.loc["U05", ["rare_codes", "confirmed_codes"]].tolist() == ["W=1", "W=1"]
    assert table.loc["U11", "condition_id"] == "ma_rag_m1"
    assert "rationale" not in table.columns
