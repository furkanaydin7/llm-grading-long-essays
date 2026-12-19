"""metrics/siwc_comparison.py (decision log 2026-11-22, open item 325).

Synthetic result files only; no network, no dataset."""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

_METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(_METRICS))
_spec = importlib.util.spec_from_file_location("siwc_comparison", _METRICS / "siwc_comparison.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

MODELS = {sc.API_LUNA: "gpt-5.6-luna", sc.SIWC_LUNA: "gpt-5.6-luna",
          sc.SIWC_ASTRA: "gpt-6-astra"}
ESSAYS = [("26FS", "GRC", f"26FS-STU-00{i}-05-grc") for i in range(1, 5)] + \
         [("25FS", "IAM", f"25FS-STU-01{i}-02-iam") for i in range(1, 5)]


def _expert(i):
    return 3 + i % 3, 2 + i % 2  # scores of C01 (max 6) and C02 (max 4)


def _write(folder, cid, essay, term, lab, rep, scores, parse_ok=True):
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "condition_id": cid, "model": MODELS[cid], "architecture": "single_pass",
        "rag_enabled": False, "essay_id": essay, "term": term, "lab_label": lab,
        "repetition": rep, "total_score": sum(scores) if parse_ok else None,
        "parse_ok": parse_ok,
        "criterion_scores": [{"criterion_id": f"C0{k + 1}", "score": s, "rationale": "r"}
                             for k, s in enumerate(scores)] if parse_ok else [],
        "usage": {"n_calls": 1, "n_retries": 0, "n_json_repaired": 0, "prompt_tokens": 100,
                  "cached_tokens": 10, "completion_tokens": 20, "reasoning_tokens": 0},
    }
    (folder / f"{essay}__rep{rep:02d}.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def tree(tmp_path):
    api = tmp_path / "main_v2" / sc.API_LUNA
    siwc = tmp_path / "siwc"
    offsets = {sc.API_LUNA: 0, sc.SIWC_LUNA: 1, sc.SIWC_ASTRA: -1}
    for cid in sc.CONDITIONS:
        folder = api if cid == sc.API_LUNA else siwc / cid
        for i, (term, lab, essay) in enumerate(ESSAYS):
            for rep in sc.REPETITIONS:
                c1, c2 = _expert(i)
                c1 = min(6, max(0, c1 + offsets[cid] + (rep + i) % 2))
                missing = cid == sc.SIWC_ASTRA and i == 0 and rep == 3
                if not missing:
                    _write(folder, cid, essay, term, lab, rep, [c1, c2])
    totals = pd.Series({e: sum(_expert(i)) for i, (_, _, e) in enumerate(ESSAYS)})
    crit = pd.DataFrame([{"essay_id": e, "criterion_id": f"C0{k + 1}", "expert_score": s}
                         for i, (_, _, e) in enumerate(ESSAYS)
                         for k, s in enumerate(_expert(i))])
    return api, siwc, totals, crit


def test_load_reads_the_three_conditions(tree):
    api, siwc, _, _ = tree
    results = sc.load(str(api), str(siwc))
    assert set(results["condition_id"]) == set(sc.CONDITIONS)


def test_load_raises_if_a_condition_is_missing(tree, tmp_path):
    api, _, _, _ = tree
    with pytest.raises(ValueError, match="no result files"):
        sc.load(str(api), str(tmp_path / "empty"))


def test_analysis_set_excludes_a_submission_incomplete_in_one_condition(tree):
    api, siwc, _, _ = tree
    essays = sc.analysis_set(sc.load(str(api), str(siwc)))
    assert ESSAYS[0][2] not in essays
    assert len(essays) == len(ESSAYS) - 1


def test_failed_result_counts_as_incomplete(tree):
    api, siwc, _, _ = tree
    term, lab, essay = ESSAYS[5]
    _write(siwc / sc.SIWC_LUNA, sc.SIWC_LUNA, essay, term, lab, 2, [], parse_ok=False)
    essays = sc.analysis_set(sc.load(str(api), str(siwc)))
    assert essay not in essays and len(essays) == len(ESSAYS) - 2


def test_differences_are_oriented_as_decided(tree):
    api, siwc, totals, crit = tree
    stat, diff = sc.evaluate(sc.load(str(api), str(siwc)), totals, crit, n_resamples=50)
    assert set(stat["condition_id"]) == set(sc.CONDITIONS)
    assert set(stat["statistic"]) == set(bs_stats())
    assert list(zip(diff["condition_a"], diff["condition_b"])).count(
        (sc.SIWC_LUNA, sc.API_LUNA)) > 0
    est = stat.set_index(["condition_id", "statistic"])["estimate"]
    for a, b in sc.COMPARISONS:
        row = diff[(diff["condition_a"] == a) & (diff["condition_b"] == b)
                   & (diff["statistic"] == "MAE")].iloc[0]
        assert row["estimate"] == pytest.approx(est[(a, "MAE")] - est[(b, "MAE")])
    assert (stat["n_essays"] == len(ESSAYS) - 1).all()


def test_token_table_sums_per_condition(tree):
    api, siwc, _, _ = tree
    table = sc.token_table([str(api), str(siwc)]).set_index("condition_id")
    n = len(ESSAYS) * len(sc.REPETITIONS)
    assert table.loc[sc.API_LUNA, "n_results"] == n
    assert table.loc[sc.SIWC_ASTRA, "n_results"] == n - 1
    assert table.loc[sc.SIWC_LUNA, "prompt_tokens"] == 100 * n
    assert list(table.index) == list(sc.CONDITIONS)


def bs_stats():
    return sc.bs.STATISTICS
