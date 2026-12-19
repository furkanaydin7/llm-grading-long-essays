"""Contents of Tables 7 to 19 of Chapter 6 from the evaluation outputs.

The key "6.5" holds the derived figures that Section 6.5 states (calls per
result, factors between the architectures, cached share, cost per result,
RAG against baseline, latency factors; open item 338). The keys "41" and "42"
hold Tables 41 and 42 of Appendix F from ``results/siwc_metrics`` (open item
343).

Reads the CSV files that ``metrics/`` wrote to ``results/main_v2_metrics``
(``compute_metrics.py``, ``result_fields.py``, ``cost_latency.py``), the
result files of ``results/main_v2`` (Tables 7 and 8), the pilot subset, and the
outputs of the rationale coding in ``results/main_v2/coding_qwen`` (Tables 14
and 15, open item 332; Tables 14 to 17 of 2026-11-24 are now 16 to 19). Where
``sensitivity_without_25fs_grc_statistics.csv`` exists, the block of Table 30
without 25FS GRC is added (open item 431, decision log entry of 2026-12-16).
Every cell is formatted as it enters the thesis, so that no figure of Chapter
6 is typed by hand. Writes one JSON file with one list of rows per table and
the shift of the kappa resamples for the table captions (open item 324).

Formats (agreed on 2026-11-24): coefficients and MAE with two decimals,
differences of coefficients with three decimals and a sign, the intra-rater
ICC with three decimals, a value that rounds to zero without a sign, and a
cost range only where the rounded bounds differ. Shares of the rationale coding
(Tables 14 and 15, agreed on 2026-11-26) as percentages with one decimal and
the number of units in parentheses, Cohen's Kappa with two decimals and a
dash where it is not defined.

STRICT LAYER SEPARATION: reads only files under ``results/`` and ``data/``;
no import from the grading code.

Usage:
    python scripts/chapter6_tables.py [--metrics-dir results/main_v2_metrics] \\
        [--results-dir results/main_v2] [--pilot-subset data/pilot_subset.csv] \\
        [--coding-dir results/main_v2/coding_qwen] [--siwc-dir results/siwc_metrics] \\
        [--out results/main_v2_metrics/chapter6_tables.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metrics"))
import analysis_sets as sets  # noqa: E402
import compute_metrics as cm  # noqa: E402

NAMES = {"Qwen/Qwen3.8-27B": "Qwen3.8-27B", "google/gemma-4-31B-it": "Gemma 4 31B",
         "gpt-5.6-luna": "GPT-5.6 Luna"}
ORDER = list(NAMES)
ARCH = {"single_pass": "single-pass", "criterion_by_criterion": "criterion-by-criterion",
        "multi_agent": "multi-agent"}
AO = list(ARCH)
STAT_LABEL = {"ICC_agreement": "ICC(A,1)", "QWK": "QWK", "MAE": "MAE",
              "CohensKappa_criteria": "Cohen’s Kappa (criteria)",
              "ICC_intra_rater": "Intra-rater ICC(A,1)"}
SHORT = {"ICC_agreement": "ICC", "QWK": "QWK", "MAE": "MAE", "CohensKappa_criteria": "Kappa"}


def arch_of(condition_id: str) -> str:
    return next(a for a in AO if condition_id.startswith(a))


def is_rag(condition_id: str) -> bool:
    return "_rag_" in condition_id


def num(x: float, decimals: int, sign: bool) -> str:
    """Rounded value with a typographic minus; zero carries no sign."""
    text = f"{x:.{decimals}f}"
    if float(text) == 0:
        return f"{0:.{decimals}f}"
    return (("+" if sign and x > 0 else "") + text).replace("-", "−")


def f2(x): return num(x, 2, False)
def f3(x): return num(x, 3, False)
def d2(x): return num(x, 2, True)
def d3(x): return num(x, 3, True)


def interval(row, fmt=f2) -> str:
    return f"{fmt(row.estimate)} [{fmt(row.ci_low)}, {fmt(row.ci_high)}]"


def cost_range(low: float, high: float) -> str:
    lo, hi = f"{low:.2f}", f"{high:.2f}"
    return lo if lo == hi else f"{lo}–{hi}"


def kappa_shift(stats: pd.DataFrame, analysis: str, prefix: str) -> list[float]:
    k = stats[(stats["analysis"] == analysis) & stats["statistic"].str.startswith(prefix)]
    if prefix == "CohensKappa_criteria":
        k = k[k["statistic"] == prefix]
    x = k["bootstrap_mean"] - k["estimate"]
    return [round(float(x.min()), 3), round(float(x.max()), 3)]


def pct(x: float) -> str:
    """Share as a percentage with one decimal."""
    return f"{x * 100:.1f}%"


def share_cell(share: float, n: int, of: bool = False) -> str:
    """Share with the number of units coded 1, and the denominator if ``of``."""
    count = int(round(share * n))
    return f"{pct(share)} ({count} of {n})" if of else f"{pct(share)} ({count})"


def kap(x: float) -> str:
    """Cohen's Kappa with two decimals, a dash where it is not defined."""
    return "–" if pd.isna(x) else num(float(x), 2, False)


CODING_ORDER = ("C", "L", "E", "S", "fully_traceable", "I", "W")


def coding_tables(coding_dir: str) -> dict:
    """Tables 14 and 15: shares and quality of the rationale coding (open item 332)."""
    c_dir = Path(coding_dir)
    cs = pd.read_csv(c_dir / "rationale_coding_shares_by_condition.csv")
    if (cs["source"] != "language model").any():
        raise ValueError("a share comes from the control sample; Table 14 assumes "
                         "accepted codes only (decision log 2026-11-18, point 5)")
    rows = []  # Table 14
    for a in AO:
        for rag in (False, True):
            g = cs[(cs["architecture"] == a) & (cs["rag_enabled"].astype(bool) == rag)]
            if g.empty:
                continue
            g = g.set_index("code")
            cells = [share_cell(g.loc[c, "share"], int(g.loc[c, "n_units"]), of=(c == "L"))
                     for c in CODING_ORDER]
            rows.append([ARCH[a], "yes" if rag else "no",
                         str(int(g.loc["C", "n_submissions"])),
                         str(int(g.loc["C", "n_units"])), *cells])
    out = {"14": rows}

    acc = pd.read_csv(c_dir / "rationale_coding_acceptance.csv").set_index("code")
    run = pd.read_csv(c_dir / "rationale_coding_run_agreement.csv").set_index("code")
    ver = pd.read_csv(c_dir / "rationale_coding_verification.csv").set_index("code")
    rows = []  # Table 15
    for code in ("C", "L", "E", "S", "W", "I"):
        a, r, v = acc.loc[code], run.loc[code], ver.loc[code]
        rows.append([code, str(int(v.rare_value)), str(int(a.n_units)), str(int(a.n_student_1)),
                     f"{int(a.disagreements)} ({kap(a.CohensKappa)})",
                     f"{pct(a.upper_bound_error_rate)} [{a.bound_limit * 100:.0f}%]",
                     "yes" if bool(a.detection_checkable) else "no",
                     f"{pct(r.percentage_agreement)} ({kap(r.CohensKappa)})",
                     f"{int(v.confirmed_total)} of {int(v.llm_rare_total)}"
                     if int(v.llm_rare_total) else "–"])
    out["15"] = rows
    out["15_check"] = {"control_units_without_llm_codes": int(acc["n_without_llm_codes"].sum()),
                       "units_without_valid_codes_in_a_run":
                           int(run["n_without_valid_codes_in_a_run"].sum()),
                       "codes_accepted": [c for c in acc.index if bool(acc.loc[c, "accepted"])]}
    return out


def build(metrics_dir: str, results_dir: str, pilot_subset: str,
          coding_dir: str = "results/main_v2/coding_qwen",
          siwc_dir: str = "results/siwc_metrics") -> dict:
    """Rows of every table, keyed by the table number."""
    m_dir = Path(metrics_dir)
    S = pd.read_csv(m_dir / "bootstrap_statistics.csv")
    D = pd.read_csv(m_dir / "bootstrap_differences.csv")
    res = cm.load_results(results_dir)
    pilot = set(pd.read_csv(pilot_subset)["submission_id"])
    meta = res.drop_duplicates("essay_id").set_index("essay_id")
    T: dict = {}

    rows = []  # Table 7
    for m in ORDER:
        reps = sets._repetitions(res, m)
        base = res[(res["model"] == m) & ~res["rag_enabled"].astype(bool)]
        scope = set(base["essay_id"])
        valid = {arch_of(c): len(sets.valid_essays(res, c, scope, reps))
                 for c in base["condition_id"].unique()}
        set_a = sets.set_a(res, m)[1]
        set_b = sets.set_b(res, m)
        rows.append([NAMES[m], str(len(scope)), str(valid["single_pass"]),
                     str(valid["criterion_by_criterion"]), str(valid["multi_agent"]),
                     str(len(set_a)), str(len(set_a - pilot)),
                     str(len(set_b[1])) if set_b else "–"])
    T["7"] = rows

    rows = []  # Table 8
    for m in ORDER:
        sub = res[res["model"] == m]
        for a in AO:
            for rag in (False, True):
                c = sub[(sub["architecture"] == a) & (sub["rag_enabled"].astype(bool) == rag)]
                fail = c[~c["parse_ok"]]
                if fail.empty:
                    continue
                essays = sorted(fail["essay_id"].unique())
                labs = pd.Series([f"{meta.loc[e, 'term']} {meta.loc[e, 'lab_label']}"
                                  for e in essays]).value_counts()
                rows.append([NAMES[m], ARCH[a] + (" with RAG" if rag else ""),
                             str(len(fail)), str(len(essays)),
                             "; ".join(f"{k} ({v})" for k, v in labs.items())])
    T["8"] = rows
    T["8_none"] = [NAMES[m] for m in ORDER if res[(res["model"] == m) & ~res["parse_ok"]].empty]

    def agreement(analysis, frame=None):  # Tables 9 and 11
        frame = S if frame is None else frame
        out = []
        for m in ORDER:
            s = frame[(frame["analysis"] == analysis) & (frame["model"] == m)
                      & ~frame["condition_id"].map(is_rag)]
            for a in AO:
                r = s[s["condition_id"].map(arch_of) == a].set_index("statistic")
                out.append([NAMES[m], ARCH[a], str(int(r.loc["MAE", "n_essays"])),
                            interval(r.loc["ICC_agreement"]), interval(r.loc["QWK"]),
                            interval(r.loc["MAE"]), interval(r.loc["CohensKappa_criteria"])])
        return out

    T["9"] = agreement("main_set_A")
    T["11"] = agreement("sensitivity_set_A_without_pilot")
    # Block of Table 30 without 25FS GRC (open items 426 and 431, decision log
    # entry of 2026-12-16), written only where the sensitivity analysis exists.
    grc = m_dir / "sensitivity_without_25fs_grc_statistics.csv"
    if grc.exists():
        SG = pd.read_csv(grc)
        T["11_without_25FS_GRC"] = agreement("set_A_without_25FS_GRC", SG)
        T["kshift_without_25FS_GRC"] = kappa_shift(SG, "set_A_without_25FS_GRC",
                                                   "CohensKappa_criteria")

    rows = []  # Table 10
    for m in ORDER:
        d = D[(D["analysis"] == "main_set_A") & (D["model"] == m)]
        for (ca, cb), g in d.groupby(["condition_a", "condition_b"], sort=False):
            g = g.set_index("statistic")
            excludes = [SHORT[s] for s in SHORT if g.loc[s, "excludes_zero"]]
            rows.append([NAMES[m], f"{ARCH[arch_of(ca)]} minus {ARCH[arch_of(cb)]}",
                         interval(g.loc["ICC_agreement"], d3), interval(g.loc["QWK"], d3),
                         interval(g.loc["MAE"], d2),
                         interval(g.loc["CohensKappa_criteria"], d3),
                         ", ".join(excludes) or "none"])
    T["10"] = rows

    rows = []  # Table 12
    for m in ORDER:
        s = S[(S["analysis"] == "main_set_A") & (S["model"] == m)
              & (S["statistic"] == "ICC_intra_rater")]
        for a in AO:
            r = s[s["condition_id"].map(arch_of) == a].iloc[0]
            rows.append([NAMES[m], ARCH[a], str(int(r.n_essays)), interval(r, f3)])
    T["12"] = rows

    u = pd.read_csv(m_dir / "agent_unanimity.csv").set_index("model")  # Table 13
    T["13"] = [[NAMES[m], f"{int(u.loc[m, 'n_results']):,}",
                f"{int(u.loc[m, 'n_criterion_scores']):,}",
                f"{u.loc[m, 'share_not_unanimous'] * 100:.1f}% "
                f"({int(u.loc[m, 'n_not_unanimous']):,})"] for m in ORDER]

    T.update(coding_tables(coding_dir))  # Tables 14 and 15

    sB, dB = S[S["analysis"] == "main_set_B"], D[D["analysis"] == "main_set_B"]
    rows = []  # Table 16
    for a in AO:
        for st in STAT_LABEL:
            here = sB[(sB["statistic"] == st) & (sB["condition_id"].map(arch_of) == a)]
            base = here[~here["condition_id"].map(is_rag)].iloc[0]
            rag = here[here["condition_id"].map(is_rag)].iloc[0]
            d = dB[(dB["statistic"] == st) & (dB["condition_a"] == rag.condition_id)
                   & (dB["condition_b"] == base.condition_id)].iloc[0]
            fmt = f3 if st == "ICC_intra_rater" else f2
            rows.append([ARCH[a], str(int(base.n_essays)), STAT_LABEL[st], fmt(base.estimate),
                         fmt(rag.estimate), interval(d, d2 if st == "MAE" else d3)])
    T["16"] = rows

    rows = []  # Table 17
    for a in ("criterion_by_criterion", "multi_agent"):
        for group, label in (("retrieval", "with retrieval"),
                             ("no_retrieval", "without retrieval")):
            k = sB[(sB["statistic"] == f"CohensKappa_criteria_{group}")
                   & (sB["condition_id"].map(arch_of) == a)]
            base = k[~k["condition_id"].map(is_rag)].iloc[0]
            rag = k[k["condition_id"].map(is_rag)].iloc[0]
            dk = dB[(dB["statistic"] == f"CohensKappa_criteria_{group}")
                    & (dB["condition_a"] == rag.condition_id)].iloc[0]
            dm = dB[(dB["statistic"] == f"MAE_partial_{group}")
                    & (dB["condition_a"] == rag.condition_id)].iloc[0]
            rows.append([ARCH[a], label, f2(base.estimate), f2(rag.estimate),
                         interval(dk, d3), interval(dm, d2)])
        g = dB[(dB["statistic"] == "CohensKappa_criteria_retrieval_minus_no_retrieval")
               & (dB["condition_a"].map(arch_of) == a)].iloc[0]
        rows.append([ARCH[a], "difference (with minus without)", "", "", interval(g, d3), ""])
    T["17"] = rows

    T["kshift"] = {"main_set_A": kappa_shift(S, "main_set_A", "CohensKappa_criteria"),
                   "sensitivity_set_A_without_pilot":
                       kappa_shift(S, "sensitivity_set_A_without_pilot", "CohensKappa_criteria"),
                   "main_set_B": kappa_shift(S, "main_set_B", "CohensKappa_criteria"),
                   "main_set_B_split": kappa_shift(S, "main_set_B", "CohensKappa_criteria_")}

    cl = pd.read_csv(m_dir / "cost_latency.csv")  # Table 18
    rows = []
    for m in ORDER:
        price = cm_prices(m)
        for a in AO:
            for rag in (False, True):
                r = cl[(cl["model"] == m) & (cl["architecture"] == a) & (cl["rag_enabled"] == rag)]
                if r.empty:
                    continue
                r = r.iloc[0]
                cached = f"{int(r.cached_input_tokens):,}" if price["cached"] is not None else "–"
                write = price["cache_write"] is not None
                rows.append([NAMES[m], ARCH[a], "yes" if rag else "no", f"{int(r.n_calls):,}",
                             str(int(r.n_calls_with_client_retries)),
                             f"{int(r.uncached_input_tokens):,}", cached,
                             f"{int(r.cache_write_tokens):,}" if write else "–",
                             str(int(r.n_results_cache_write_not_reported)) if write else "–",
                             f"{int(r.output_tokens):,}", cost_range(r.cost_usd_low, r.cost_usd_high),
                             f"{r.median_latency_s:.1f}"])
    T["18"] = rows
    T["18_check"] = {"parts_exceed": int(cl["n_results_parts_exceed_prompt_tokens"].sum()),
                     "total_low": round(float(cl["cost_usd_low"].sum()), 2),
                     "total_high": round(float(cl["cost_usd_high"].sum()), 2)}
    T["6.5"] = section65_figures(cl)  # open item 338
    T.update(siwc_tables(siwc_dir))  # Tables 41 and 42, open item 343

    cp = pd.read_csv(m_dir / "cost_by_provider.csv")  # Table 19
    T["19"] = [[r.provider, cost_range(r.computed_cost_usd_low, r.computed_cost_usd_high),
                cost_range(r.other_runs_cost_usd_low, r.other_runs_cost_usd_high),
                f"{r.billed_cost_usd:.2f}", d2(r.difference_usd_low_bound),
                d2(r.difference_usd_high_bound)] for r in cp.itertuples()]
    return T


SIWC_SERIES = [("single_pass_gpt_5_6_luna", "GPT-5.6 Luna, API"),
               ("single_pass_gpt_5_6_luna_siwc", "GPT-5.6 Luna, Sign in with ChatGPT"),
               ("single_pass_gpt_6_astra_siwc", "GPT-6 Astra, Sign in with ChatGPT")]
SIWC_PAIRS = [("single_pass_gpt_5_6_luna_siwc", "single_pass_gpt_5_6_luna"),       # route
              ("single_pass_gpt_6_astra_siwc", "single_pass_gpt_5_6_luna_siwc")]  # model


def siwc_tables(siwc_dir: str) -> dict:
    """Tables 41 and 42 of Appendix F (Section 6.6; open item 343, where they
    were Tables 20 and 21) from ``results/siwc_metrics``, which
    ``metrics/siwc_comparison.py`` writes. Empty if the folder is missing."""
    d = Path(siwc_dir)
    if not (d / "siwc_statistics.csv").exists():
        return {}
    S = pd.read_csv(d / "siwc_statistics.csv").set_index(["condition_id", "statistic"])
    D = pd.read_csv(d / "siwc_differences.csv").set_index(["condition_a", "condition_b", "statistic"])
    t41 = []
    for cid, label in SIWC_SERIES:
        r = S.loc[cid]
        t41.append([label, str(int(r.loc["ICC_agreement"].n_essays)),
                    interval(r.loc["ICC_agreement"]), interval(r.loc["QWK"]),
                    interval(r.loc["MAE"]), interval(r.loc["CohensKappa_criteria"]),
                    interval(r.loc["ICC_intra_rater"], f3)])
    t42 = []
    for st in ("ICC_agreement", "QWK", "MAE", "CohensKappa_criteria", "ICC_intra_rater"):
        fmt = d2 if st == "MAE" else d3
        t42.append([STAT_LABEL[st]] + [interval(D.loc[(a, b, st)], fmt) for a, b in SIWC_PAIRS])
    k = S.xs("CohensKappa_criteria", level="statistic")
    shift = (k["bootstrap_mean"] - k["estimate"]).loc[[c for c, _ in SIWC_SERIES]]
    return {"41": t41, "42": t42,
            "41_kshift": [round(float(shift.min()), 3), round(float(shift.max()), 3)]}


def section65_figures(cl: pd.DataFrame) -> dict:
    """Derived figures that Section 6.5 states, from ``cost_latency.csv``
    (open item 338). Factors compare conditions of the same model and the
    same retrieval setting, per result. Cost factors and costs per result are
    given for the lower and the upper bound of the cost. Shares of cached
    input relate cached tokens to all input tokens (uncached, cached and
    cache-write)."""
    cl = cl.copy()
    cl["input"] = cl["uncached_input_tokens"] + cl["cached_input_tokens"] + cl["cache_write_tokens"]
    cell = {(r.model, r.architecture, bool(r.rag_enabled)): r for r in cl.itertuples()}

    def ratio(m, rag, a, b, col):
        x, y = cell.get((m, a, rag)), cell.get((m, b, rag))
        if x is None or y is None:
            return None
        return (getattr(y, col) / y.n_results) / (getattr(x, col) / x.n_results)

    out: dict = {"n_results": int(cl["n_results"].sum()),
                 "total_cost_usd": [round(float(cl["cost_usd_low"].sum()), 2),
                                    round(float(cl["cost_usd_high"].sum()), 2)],
                 "calls_with_client_retries": int(cl["n_calls_with_client_retries"].sum())}
    calls = {}
    for a in AO:
        for label, sel in (("baselines", ~cl["rag_enabled"].astype(bool)), ("all", cl["rag_enabled"] == cl["rag_enabled"])):
            g = cl[(cl["architecture"] == a) & sel]
            calls[f"{ARCH[a]}, {label}"] = round(float(g["n_calls"].sum() / g["n_results"].sum()), 2)
    out["calls_per_result"] = calls
    factors = []
    for m in ORDER:
        for rag in (False, True):
            if (m, "single_pass", rag) not in cell:
                continue
            for a, b in (("single_pass", "criterion_by_criterion"),
                         ("criterion_by_criterion", "multi_agent"),
                         ("single_pass", "multi_agent")):
                if (m, b, rag) not in cell:
                    continue
                f = {"model": NAMES[m], "rag": rag, "from": ARCH[a], "to": ARCH[b]}
                for col, key in (("input", "input"), ("output_tokens", "output"),
                                 ("cost_usd_low", "cost_low"), ("cost_usd_high", "cost_high")):
                    f[key] = round(ratio(m, rag, a, b, col), 2)
                x, y = cell[(m, a, rag)], cell[(m, b, rag)]
                f["latency_per_call"] = round(float(x.median_latency_s / y.median_latency_s), 2)
                factors.append(f)
    out["factors"] = factors
    per = []
    for r in cl.itertuples():
        per.append({"model": NAMES[r.model], "architecture": ARCH[r.architecture],
                    "rag": bool(r.rag_enabled),
                    "cost_per_result_us_cents": [round(100 * r.cost_usd_low / r.n_results, 3),
                                                 round(100 * r.cost_usd_high / r.n_results, 3)],
                    "cached_input_share_pct": round(100 * r.cached_input_tokens / r.input, 1),
                    "median_latency_s": round(float(r.median_latency_s), 1)})
    out["per_condition"] = sorted(per, key=lambda d: (ORDER.index(next(k for k, v in NAMES.items() if v == d["model"])),
                                                     AO.index(next(k for k, v in ARCH.items() if v == d["architecture"])), d["rag"]))
    rag_vs = []
    for m in ORDER:
        for a in AO:
            if (m, a, True) in cell and (m, a, False) in cell:
                x, y = cell[(m, a, False)], cell[(m, a, True)]
                rag_vs.append({"model": NAMES[m], "architecture": ARCH[a],
                               "total_cost_ratio": round(float(y.cost_usd_low / x.cost_usd_low), 3),
                               "cost_per_result_change_pct": round(100 * ((y.cost_usd_low / y.n_results) / (x.cost_usd_low / x.n_results) - 1), 1)})
    out["rag_against_baseline"] = rag_vs
    return out


def cm_prices(model: str) -> dict:
    """Prices of ``metrics/cost_latency.py``; None marks tokens the provider does not report."""
    import cost_latency  # noqa: E402  (metrics/ is on the path)
    return cost_latency.PRICES[model]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--metrics-dir", default="results/main_v2_metrics")
    p.add_argument("--results-dir", default="results/main_v2")
    p.add_argument("--pilot-subset", default="data/pilot_subset.csv")
    p.add_argument("--coding-dir", default="results/main_v2/coding_qwen")
    p.add_argument("--siwc-dir", default="results/siwc_metrics")
    p.add_argument("--out", default="results/main_v2_metrics/chapter6_tables.json")
    args = p.parse_args()
    tables = build(args.metrics_dir, args.results_dir, args.pilot_subset, args.coding_dir,
                   args.siwc_dir)
    Path(args.out).write_text(json.dumps(tables, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out} ({sum(1 for k in tables if k.isdigit())} tables)")


if __name__ == "__main__":
    main()
