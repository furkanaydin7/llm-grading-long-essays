"""Contents of Appendices E and F from the evaluation outputs.

Appendix E holds the supplementary results of SRQ1 (Section 6.2, open items
330 and 347, decision log entry of 2026-11-14 on the results by term and lab),
Appendix F those of SRQ2 (Section 6.3, open item 334). Every cell is formatted
as it enters the thesis, with the formats of ``scripts/chapter6_tables.py``
(agreed on 2026-11-24), so that no figure of the appendix is typed by hand.

Layout rule (student, 2026-12-06): no appendix table has more than seven
columns, so that every table fits a portrait page. Groups are written as
rows, not as columns, following the layout of Table 9.

Tables:
  E1-E3  agreement by term and lab and by cohort on Set A, one table per
         model, rows term and lab by architecture, the four statistics of
         SRQ1 as point estimates (``agreement_by_term_and_lab.csv``)
  E4     differences between the architectures on Set A without the pilot
         subset (``bootstrap_differences.csv``), and where it exists the block
         without 25FS GRC (``sensitivity_without_25fs_grc_differences.csv``,
         open item 431, decision log entry of 2026-12-16)
  E5     per-criterion differences, criterion-by-criterion minus single-pass,
         normalised by the maximum points (``criterion_differences.csv``)
  E6     Cohen's Kappa with and without level descriptors
         (``level_descriptor_agreement.csv``)
  E7     mean normalised absolute deviation of the image-dependent criteria
         (``image_criteria_deviation.csv``)
  E8-E9  submissions with suspected damaged tables, all labs and
         25FS Application Security (``table_damage_comparison.csv``)
  E10    simulation of the shift of the pooled kappa
         (``results/simulation/kappa_bootstrap_shift.csv``)
  F1     differences in intra-rater ICC(A,1) on Set A (``bootstrap_differences.csv``)
  F2     human coder against GLM-5.2 on the control units, per code
         (``rationale_coding_acceptance.csv``)
  F3     disagreements per code and condition
         (``rationale_coding_disagreements_by_condition.csv``)

STRICT LAYER SEPARATION: reads only CSV files under ``results/``; no import
from the grading code.

Usage:
    python scripts/appendix_tables.py [--metrics-dir results/main_v2_metrics] \\
        [--simulation results/simulation/kappa_bootstrap_shift.csv] \\
        [--coding-dir results/main_v2/coding_qwen] \\
        [--out results/main_v2_metrics/appendix_tables.json] [--docx <file>]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "chapter6_tables", Path(__file__).resolve().parent / "chapter6_tables.py")
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)

NAMES, ORDER, ARCH, AO = ct.NAMES, ct.ORDER, ct.ARCH, ct.AO
f2, f3, d2, d3, interval, kap = ct.f2, ct.f3, ct.d2, ct.d3, ct.interval, ct.kap
SHORT = ct.SHORT
MAX_COLUMNS = 7

LAB_ORDER = ["Application Security", "GRC", "IAM", "Incident Response",
             "Information Security / Data Classification", "IoT Security"]
# Marks of Section 6.2: underspecified criterion (open item 53) and criteria
# whose name and description state different points per CVE (open item 322).
MARKS = {("26FS", "GRC", "C06"): "a",
         ("26FS", "Application Security", "C02"): "b",
         ("26FS", "Application Security", "C03"): "b",
         ("26FS", "Application Security", "C04"): "b"}
CODE_ORDER = ["C", "L", "E", "S", "W", "I"]
STATS = ("ICC_agreement", "QWK", "MAE", "CohensKappa_criteria")
STRUCTURE = {"corpus": "corpus", "uniform_3": "3 per stratum", "uniform_6": "6 per stratum",
             "uniform_10": "10 per stratum", "uniform_21": "21 per stratum"}
DAMAGE_SCOPES = {"E8": "all labs", "E9": "25FS Application Security"}
DAMAGE_GROUPS = (("flagged", "suspected damaged table"), ("remaining", "remaining"))


def opt(x, fmt=f2) -> str:
    """Formatted value, or a dash where a statistic is not defined."""
    return "–" if pd.isna(x) else fmt(float(x))


def lab_key(term: str, lab: str) -> tuple:
    return (term, LAB_ORDER.index(lab) if lab in LAB_ORDER else 99, lab)


def by_term_and_lab(g: pd.DataFrame) -> dict:
    """Tables E1 to E3: one table per model, rows term and lab (then cohort)
    by architecture, columns the four statistics of SRQ1."""
    cells = g[g["level"] == "term_and_lab"][["term", "lab_label"]].drop_duplicates()
    cells = sorted(map(tuple, cells.values), key=lambda c: lab_key(*c))
    spec = [("term_and_lab", t, l, f"{t} {l}") for t, l in cells]
    spec += [("cohort", t, None, f"{t} (all labs)")
             for t in sorted(g.loc[g["level"] == "cohort", "term"].unique())]
    out = {}
    for m in ORDER:
        rows = []
        for level, term, lab, label in spec:
            sel = (g["model"] == m) & (g["level"] == level) & (g["term"] == term)
            if lab is not None:
                sel &= g["lab_label"] == lab
            for a in AO:
                h = g[sel & (g["architecture"] == a)]
                if h.empty:
                    rows.append([label, ARCH[a], "0"] + ["–"] * len(STATS))
                    continue
                r = h.iloc[0]
                rows.append([label, ARCH[a], str(int(r.n_submissions))]
                            + [opt(r[s]) for s in STATS])
        out[m] = rows
    return out


def differences(D: pd.DataFrame, analysis: str, stats: tuple) -> list:
    rows = []
    for m in ORDER:
        d = D[(D["analysis"] == analysis) & (D["model"] == m)]
        for (ca, cb), h in d.groupby(["condition_a", "condition_b"], sort=False):
            h = h.set_index("statistic")
            row = [NAMES[m], f"{ARCH[ct.arch_of(ca)]} minus {ARCH[ct.arch_of(cb)]}"]
            for s in stats:
                row.append(interval(h.loc[s], d2 if s == "MAE" else d3))
            label = SHORT if len(stats) > 1 else {s: "yes" for s in stats}
            excl = [label[s] for s in stats if h.loc[s, "excludes_zero"]]
            row.append(", ".join(excl) or ("none" if len(stats) > 1 else "no"))
            rows.append(row)
    return rows


def criterion_table(c: pd.DataFrame) -> list:
    rows = []
    keys = c[["term", "lab_label", "criterion_id"]].drop_duplicates()
    keys = sorted(map(tuple, keys.values), key=lambda k: (*lab_key(k[0], k[1]), k[2]))
    for term, lab, cid in keys:
        h = c[(c["term"] == term) & (c["lab_label"] == lab) & (c["criterion_id"] == cid)]
        first = h.iloc[0]
        row = [f"{term} {lab}", cid + MARKS.get((term, lab, cid), ""), f"{first.max_points:g}",
               "yes" if first.has_level_descriptors else "no"]
        for m in ORDER:
            r = h[h["model"] == m]
            row.append(interval(r.iloc[0].rename({"difference": "estimate"}), d2)
                       if len(r) else "–")
        rows.append(row)
    return rows


def level_table(lv: pd.DataFrame) -> list:
    groups = (("with_level_descriptors", "with level descriptors (17)"),
              ("without_level_descriptors", "without level descriptors (74)"))
    rows = []
    for m in ORDER:
        for a in AO:
            for grp, label in groups:
                r = lv[(lv["model"] == m) & (lv["condition_id"].map(ct.arch_of) == a)
                       & (lv["group"] == grp)].iloc[0]
                rows.append([NAMES[m], ARCH[a], label, str(int(r.n_pairs)),
                             interval(r.rename({"CohensKappa_criteria": "estimate"})),
                             f2(r.bootstrap_mean)])
    return rows


def image_table(im: pd.DataFrame) -> list:
    rows = []
    for m in ORDER:
        for a in AO:
            h = im[(im["model"] == m) & (im["architecture"] == a)].set_index("group")
            r = h.iloc[0]
            rows.append([NAMES[m], ARCH[a], str(int(r.n_submissions)),
                         f"{interval(h.loc['image'])} ({int(r.n_pairs_image)})",
                         f"{interval(h.loc['rest'])} ({int(r.n_pairs_rest)})",
                         interval(h.loc["image_minus_rest"], d2)])
    return rows


def damage_table(td: pd.DataFrame, scope: str) -> list:
    rows = []
    for m in ORDER:
        for a in AO:
            h = td[(td["model"] == m) & (td["architecture"] == a)
                   & (td["scope"] == scope)].set_index("group")
            for grp, label in DAMAGE_GROUPS:
                r = h.loc[grp]
                rows.append([NAMES[m], ARCH[a], label, str(int(r.n_submissions)),
                             opt(r.MAE), opt(r.QWK), opt(r.ICC_agreement)])
    return rows


def simulation_table(sim: pd.DataFrame) -> list:
    rows = []
    for _, r in sim.iterrows():
        rows.append([STRUCTURE.get(r.structure, r.structure), f"{r.rho:g}",
                     f3(r.kappa_estimate_mean), f3(r.kappa_bootstrap_mean_mean),
                     f"{d3(r.kappa_shift_mean)} ({r.kappa_shift_se:.4f})",
                     f2(r.kappa_position_mean),
                     f"{d3(r.mae_shift_mean)} ({r.mae_shift_se:.4f})"])
    return rows


def coding_cross_table(acc: pd.DataFrame) -> list:
    """Table F2. The number of disagreements is the sum of the two mixed
    columns, so it is not repeated as a column of its own."""
    acc = acc.set_index("code")
    rows = []
    for code in CODE_ORDER:
        r = acc.loc[code]
        assert int(r.disagreements) == int(r.student1_llm0) + int(r.student0_llm1)
        rows.append([code, str(int(r.n_units)), str(int(r.student1_llm1)),
                     str(int(r.student1_llm0)), str(int(r.student0_llm1)),
                     str(int(r.student0_llm0)), kap(r.CohensKappa)])
    return rows


def coding_by_condition(dis: pd.DataFrame) -> tuple[list, list]:
    conds = []
    for rag in (False, True):
        for a in AO:
            conds += [x for x in dis["condition_id"].unique()
                      if ct.arch_of(x) == a and ct.is_rag(x) == rag]
    header = [ARCH[ct.arch_of(c)] + (" with RAG" if ct.is_rag(c) else "") for c in conds]
    rows = []
    for code in CODE_ORDER:
        row = [code]
        for c in conds:
            r = dis[(dis["condition_id"] == c) & (dis["code"] == code)].iloc[0]
            row.append(f"{int(r.disagreements)} of {int(r.n_units)}")
        rows.append(row)
    return header, rows


def build(metrics_dir: str, simulation: str, coding_dir: str) -> dict:
    m_dir, c_dir = Path(metrics_dir), Path(coding_dir)
    D = pd.read_csv(m_dir / "bootstrap_differences.csv")
    T = {}
    sub = by_term_and_lab(pd.read_csv(m_dir / "agreement_by_term_and_lab.csv"))
    for key, m in zip(("E1", "E2", "E3"), ORDER):
        T[key] = sub[m]
    T["E4"] = differences(D, "sensitivity_set_A_without_pilot", STATS)
    # Block of Table 31 without 25FS GRC (open items 426 and 431, decision log
    # entry of 2026-12-16), written only where the sensitivity analysis exists.
    grc = m_dir / "sensitivity_without_25fs_grc_differences.csv"
    if grc.exists():
        T["E4_without_25FS_GRC"] = differences(pd.read_csv(grc), "set_A_without_25FS_GRC",
                                               STATS)
    T["E5"] = criterion_table(pd.read_csv(m_dir / "criterion_differences.csv"))
    T["E6"] = level_table(pd.read_csv(m_dir / "level_descriptor_agreement.csv"))
    T["E7"] = image_table(pd.read_csv(m_dir / "image_criteria_deviation.csv"))
    td = pd.read_csv(m_dir / "table_damage_comparison.csv")
    for key, scope in DAMAGE_SCOPES.items():
        T[key] = damage_table(td, scope)
    T["E10"] = simulation_table(pd.read_csv(simulation))
    T["F1"] = differences(D, "main_set_A", ("ICC_intra_rater",))
    T["F2"] = coding_cross_table(pd.read_csv(c_dir / "rationale_coding_acceptance.csv"))
    T["F3_header"], T["F3"] = coding_by_condition(
        pd.read_csv(c_dir / "rationale_coding_disagreements_by_condition.csv"))
    return T


_AGREE = ["Term and lab", "Architecture", "n", "ICC(A,1)", "QWK", "MAE",
          "Cohen’s Kappa (criteria)"]
_DAMAGE = ["Model", "Architecture", "Group", "n", "MAE", "QWK", "ICC(A,1)"]
HEADERS = {
    "E1": _AGREE, "E2": _AGREE, "E3": _AGREE,
    "E4": ["Model", "Comparison", "ICC(A,1)", "QWK", "MAE",
           "Cohen’s Kappa (criteria)", "Intervals excluding zero"],
    "E4_without_25FS_GRC": ["Model", "Comparison", "ICC(A,1)", "QWK", "MAE",
                            "Cohen’s Kappa (criteria)", "Intervals excluding zero"],
    "E5": ["Term and lab", "Criterion", "Max. points", "Level descriptors",
           "Qwen3.8-27B", "Gemma 4 31B", "GPT-5.6 Luna"],
    "E6": ["Model", "Architecture", "Criteria", "Pairs", "Cohen’s Kappa", "Bootstrap mean"],
    "E7": ["Model", "Architecture", "Submissions", "Image-dependent criteria (pairs)",
           "Remaining criteria (pairs)", "Difference"],
    "E8": _DAMAGE, "E9": _DAMAGE,
    "E10": ["Structure", "ρ", "Mean kappa estimate", "Mean of resample means",
            "Kappa shift (SE)", "Position in interval", "MAE shift (SE)"],
    "F1": ["Model", "Comparison", "Intra-rater ICC(A,1)", "Interval excludes zero"],
    "F2": ["Code", "Control units", "Both 1", "Human 1, GLM-5.2 0", "Human 0, GLM-5.2 1",
           "Both 0", "κ"],
}
# Leading columns whose repeated values are shown only in the first row of a group.
GROUP_COLUMNS = {"E1": 1, "E2": 1, "E3": 1, "E4": 1, "E4_without_25FS_GRC": 1, "E5": 1, "E6": 2, "E7": 1,
                 "E8": 2, "E9": 2, "F1": 1}
_AGREE_CAPTION = ("by term and lab and by cohort on Set A. Point estimates averaged over "
                  "the repetitions, without intervals. n is the number of submissions in "
                  "Set A of the model.")
CAPTIONS = {
    "E1": f"Table E1: Agreement of Qwen3.8-27B with the expert grades {_AGREE_CAPTION}",
    "E2": f"Table E2: Agreement of Gemma 4 31B with the expert grades {_AGREE_CAPTION}",
    "E3": f"Table E3: Agreement of GPT-5.6 Luna with the expert grades {_AGREE_CAPTION}",
    "E4": "Table E4: Differences in agreement between the architectures within each model on Set A without the pilot subset, with 95% intervals from the paired bootstrap of Section 6.2",
    "E4_without_25FS_GRC": "Table E4, block without 25FS GRC: Differences in agreement between the architectures within each model on Set A without the 20 submissions of 25FS GRC, with 95% intervals from the paired bootstrap of Section 6.2",
    "E5": "Table E5: Difference per criterion, criterion-by-criterion minus single-pass, divided by the maximum points of the criterion, on Set A, with 95% interval. a: underspecified criterion (Section 4.2). b: name and description state different points per CVE (Section 4.2).",
    "E6": "Table E6: Cohen’s Kappa on criterion scores of the 17 criteria with and the 74 criteria without level descriptors on Set A, with 95% interval and the mean of the bootstrap resamples. Pairs are pairs of submission and criterion.",
    "E7": "Table E7: Mean normalised absolute deviation from the expert criterion scores of the image-dependent criteria and of the remaining criteria of the same two rubrics (25FS IoT Security and 26FS Incident Response) on Set A, as defined in Section 6.2, with 95% interval",
    "E8": "Table E8: Agreement of the submissions with a suspected damaged table and of the remaining submissions on Set A, all labs. Suspected damaged tables as flagged in Section 4.1. Point estimates averaged over the repetitions.",
    "E9": "Table E9: Agreement of the submissions with a suspected damaged table and of the remaining submissions on Set A, 25FS Application Security. Suspected damaged tables as flagged in Section 4.1. Point estimates averaged over the repetitions.",
    "E10": "Table E10: Simulated shift of the pooled Cohen’s Kappa in the stratified bootstrap. The expert score of a criterion is its maximum points times a draw from Beta(4, 1), rounded to an integer. The model score equals the expert score with probability ρ and is otherwise an independent draw from the same distribution. The corpus structure has the eleven strata of term and lab with their numbers of submissions, and each uniform structure has the stated number of submissions in each stratum. All structures use the eleven rubrics. Each scenario has 200 synthetic data sets with one repetition and 2,000 resamples each, with seed 42. SE is the Monte Carlo standard error. The position in the interval is the distance of the estimate from the lower bound divided by the width of the interval, averaged over the data sets. The MAE of the total score serves as a control.",
    "F1": "Table F1: Differences in intra-rater ICC(A,1) between the architectures within each model on Set A, with 95% intervals from the paired bootstrap of Section 6.2",
    "F2": "Table F2: Codes of the human coder and of GLM-5.2 on the control units. A disagreement is a unit in one of the two mixed columns. κ denotes Cohen’s Kappa, with a dash where it is not defined.",
    "F3": "Table F3: Disagreements between the human coder and GLM-5.2 per code and condition, as disagreements of control units",
}


def grouped(rows: list, k: int) -> list:
    """Blank the first k columns where they repeat the row above."""
    out, prev = [], [None] * k
    for r in rows:
        shown = list(r)
        for i in range(k):
            if r[i] == prev[i] and all(r[j] == prev[j] for j in range(i)):
                shown[i] = ""
        prev = r[:k]
        out.append(shown)
    return out


def _cell(cell, text, bold=False):
    from docx.shared import Pt
    cell.text = ""
    run = cell.paragraphs[0].add_run(text)
    run.bold = bold
    run.font.size = Pt(8)


def write_docx(T: dict, path: str) -> None:
    from docx import Document
    from docx.shared import Cm
    doc = Document()
    sec = doc.sections[0]
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.5))

    def table(key, header, rows):
        assert len(header) <= MAX_COLUMNS, (key, len(header))
        doc.add_paragraph(CAPTIONS[key])
        t = doc.add_table(rows=0, cols=len(header))
        t.style = "Table Grid"
        cells = t.add_row().cells
        for i, h in enumerate(header):
            _cell(cells[i], h, bold=True)
        for r in grouped(rows, GROUP_COLUMNS.get(key, 0)):
            cells = t.add_row().cells
            for i, v in enumerate(r):
                _cell(cells[i], v)
        doc.add_paragraph("")

    for key in ("E1", "E2", "E3", "E4", "E4_without_25FS_GRC", "E5", "E6", "E7", "E8", "E9",
                "E10", "F1", "F2"):
        if key in T:
            table(key, HEADERS[key], T[key])
    table("F3", ["Code"] + T["F3_header"], T["F3"])
    doc.save(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--metrics-dir", default="results/main_v2_metrics")
    p.add_argument("--simulation", default="results/simulation/kappa_bootstrap_shift.csv")
    p.add_argument("--coding-dir", default="results/main_v2/coding_qwen")
    p.add_argument("--out", default="results/main_v2_metrics/appendix_tables.json")
    p.add_argument("--docx", default=None, help="also write the tables to this .docx file")
    args = p.parse_args()
    T = build(args.metrics_dir, args.simulation, args.coding_dir)
    for key, rows in T.items():
        if key != "F3_header":
            assert all(len(r) <= MAX_COLUMNS for r in rows), key
    Path(args.out).write_text(json.dumps(T, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.out} ({len(T) - 1} tables)")
    if args.docx:
        write_docx(T, args.docx)
        print(f"wrote {args.docx}")


if __name__ == "__main__":
    main()
