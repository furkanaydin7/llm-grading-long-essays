"""Simulation of the shift of the pooled Cohen's Kappa in the stratified bootstrap.

Decision log entry of 2026-11-28 ("Simulation of the shift of the pooled
Cohen's Kappa in the stratified bootstrap", open item 345), note of
2026-11-22 on open item 324.

The stratified paired bootstrap of the entry of 2026-10-28 draws submissions
with replacement within each combination of term and lab. A submission drawn
twice adds its own pair of model and expert score to both score
distributions from which the chance agreement of each criterion is
estimated, so the pooled kappa of the resamples lies below the full-sample
estimate. This script measures the size of that shift on synthetic scores.

Design (fixed in the decision log before the first run):
- Structures: the corpus structure (eleven strata with the numbers of
  submissions in ``data/corpus_included.csv`` and the criteria and maximum
  points of the eleven rubrics) and four uniform structures with 3, 6, 10
  and 21 submissions in each of the eleven strata, with the same rubrics.
- Expert score of a criterion: maximum points times a draw from Beta(4, 1),
  rounded to an integer. Model score: the expert score with probability
  rho, otherwise an independent draw from the same distribution. Under this
  generator the expected pooled kappa equals rho.
- rho = 0.2 and rho = 0.5; one repetition per data set; 200 data sets per
  scenario, 2,000 resamples per data set; seed 42.
- The statistic and the draw are those of the evaluation:
  ``stats.pooled_kappa``, ``stats.mae`` and ``bootstrap.resample_indices``.
- Reported per scenario: mean full-sample kappa, mean of the resample means,
  mean shift with its Monte Carlo standard error, and the mean relative
  position of the estimate in the 95 % percentile interval; the MAE of the
  total score in the same way as a control.

Rule (decision log, 2026-11-28): the simulation reproduces the shift if, on
the corpus structure with rho = 0.2, the mean kappa shift is negative and
larger in magnitude than three standard errors, and the mean MAE shift lies
within three standard errors of zero.

STRICT LAYER SEPARATION: reads only ``data/corpus_included.csv`` (numbers
of submissions per stratum) and the rubric files; no result file, no grading
code, no expert grade.

Usage:
    python metrics/simulate_kappa_bootstrap.py \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--datasets 200] [--resamples 2000] [--seed 42] \
        [--only corpus_rho0.2 ...] [--out-dir results/simulation]

Each scenario has its own random generator, spawned from the seed in the
fixed order of SCENARIOS, so a scenario gives the same result whether it is
run alone (``--only``) or together with the others. Rows of scenarios run
earlier are kept in the output file and replaced when run again.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import bootstrap as bs
    import stats as st
except ImportError:  # imported as part of a package
    from metrics import bootstrap as bs
    from metrics import stats as st

SEED = 42
N_DATASETS = 200
N_RESAMPLES = 2_000
BETA_A, BETA_B = 4.0, 1.0
RHOS = (0.2, 0.5)
UNIFORM_SIZES = (3, 6, 10, 21)
STRUCTURES = ("corpus",) + tuple(f"uniform_{n}" for n in UNIFORM_SIZES)
SCENARIOS = tuple(f"{s}_rho{r}" for s in STRUCTURES for r in RHOS)
REFERENCE_SCENARIO = "corpus_rho0.2"
OUTPUT_NAME = "kappa_bootstrap_shift.csv"


@dataclass
class Structure:
    """Number of submissions and the criterion maxima of each stratum."""
    sizes: list[int]
    maxima: list[list[int]]


def load_rubric_maxima(rubric_dir: str) -> dict[tuple[str, str], list[int]]:
    out = {}
    for path in sorted(Path(rubric_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        out[(str(data["term"]), data["lab_label"])] = [
            int(round(float(c["max_points"]))) for c in data["criteria"]]
    return out


def corpus_structure(corpus_csv: str, rubric_dir: str) -> Structure:
    maxima = load_rubric_maxima(rubric_dir)
    counts = (pd.read_csv(corpus_csv).groupby(["term", "lab_label"]).size()
              .sort_index())
    keys = [(str(t), l) for t, l in counts.index]
    missing = [k for k in keys if k not in maxima]
    if missing:
        raise KeyError(f"no rubric for {missing}")
    return Structure(sizes=[int(n) for n in counts.to_numpy()],
                     maxima=[maxima[k] for k in keys])


def uniform_structure(base: Structure, size: int) -> Structure:
    return Structure(sizes=[size] * len(base.sizes), maxima=base.maxima)


@dataclass
class DataSet:
    analysis: bs.Analysis      # strata of essay positions (used for the draw)
    pred: np.ndarray           # (n_pairs,) model criterion scores
    truth: np.ndarray          # (n_pairs,) expert criterion scores
    item: np.ndarray           # (n_pairs,) criterion code, unique per stratum
    starts: np.ndarray         # (n_essays,) first pair of each essay
    lengths: np.ndarray        # (n_essays,) number of pairs of each essay
    model_totals: np.ndarray   # (n_essays,)
    expert_totals: np.ndarray  # (n_essays,)


def simulate_dataset(structure: Structure, rho: float, rng: np.random.Generator) -> DataSet:
    """One synthetic data set with the given structure and agreement rho."""
    preds, truths, items, starts, lengths, strata = [], [], [], [], [], []
    m_tot, e_tot = [], []
    essay, pair, item_offset = 0, 0, 0
    for size, maxima in zip(structure.sizes, structure.maxima):
        mx = np.asarray(maxima, dtype=float)
        k = len(mx)
        expert = np.rint(mx * rng.beta(BETA_A, BETA_B, size=(size, k))).astype(np.int64)
        other = np.rint(mx * rng.beta(BETA_A, BETA_B, size=(size, k))).astype(np.int64)
        copy = rng.random((size, k)) < rho
        model = np.where(copy, expert, other)
        strata.append(np.arange(essay, essay + size))
        for e in range(size):
            truths.append(expert[e]); preds.append(model[e])
            items.append(np.arange(item_offset, item_offset + k))
            starts.append(pair); lengths.append(k)
            m_tot.append(int(model[e].sum())); e_tot.append(int(expert[e].sum()))
            pair += k
        essay += size
        item_offset += k
    expert_totals = np.asarray(e_tot, dtype=np.int64)
    analysis = bs.Analysis(essays=[str(i) for i in range(essay)], strata=strata,
                           expert_totals=expert_totals)
    return DataSet(analysis=analysis, pred=np.concatenate(preds),
                   truth=np.concatenate(truths), item=np.concatenate(items),
                   starts=np.asarray(starts, dtype=np.int64),
                   lengths=np.asarray(lengths, dtype=np.int64),
                   model_totals=np.asarray(m_tot, dtype=np.int64),
                   expert_totals=expert_totals)


def pair_positions(ds: DataSet, idx: np.ndarray) -> np.ndarray:
    """Positions of all criterion pairs of the essays at ``idx``, in draw order.

    Equivalent to concatenating the pair range of every drawn essay, as
    ``bootstrap.statistics`` does.
    """
    lens = ds.lengths[idx]
    offsets = np.repeat(np.cumsum(lens) - lens, lens)
    return np.repeat(ds.starts[idx], lens) + (np.arange(lens.sum()) - offsets)


def kappa_and_mae(ds: DataSet, idx: np.ndarray) -> tuple[float, float]:
    pidx = pair_positions(ds, idx)
    kappa = st.pooled_kappa(ds.pred[pidx], ds.truth[pidx], ds.item[pidx])
    mae = st.mae(ds.model_totals[idx], ds.expert_totals[idx])
    return kappa, mae


def bootstrap_dataset(ds: DataSet, n_resamples: int, rng: np.random.Generator) -> dict:
    """Full-sample estimate, resample mean and interval position for one data set."""
    full_k, full_m = kappa_and_mae(ds, np.arange(len(ds.analysis.essays)))
    ks = np.empty(n_resamples)
    ms = np.empty(n_resamples)
    for b in range(n_resamples):
        ks[b], ms[b] = kappa_and_mae(ds, bs.resample_indices(ds.analysis, rng))
    out = {}
    for name, full, sample in (("kappa", full_k, ks), ("mae", full_m, ms)):
        ok = sample[~np.isnan(sample)]
        lo, hi = np.percentile(ok, [2.5, 97.5])
        out[f"{name}_estimate"] = full
        out[f"{name}_bootstrap_mean"] = float(ok.mean())
        out[f"{name}_shift"] = float(ok.mean()) - full
        out[f"{name}_position"] = (full - lo) / (hi - lo) if hi > lo else float("nan")
        out[f"{name}_n_undefined"] = int(sample.size - ok.size)
    return out


def run_scenario(structure: Structure, rho: float, n_datasets: int, n_resamples: int,
                 rng: np.random.Generator) -> dict:
    rows = [bootstrap_dataset(simulate_dataset(structure, rho, rng), n_resamples, rng)
            for _ in range(n_datasets)]
    df = pd.DataFrame(rows)
    out = {"n_datasets": n_datasets, "n_resamples": n_resamples,
           "n_submissions": int(sum(structure.sizes)),
           "stratum_sizes": " ".join(str(n) for n in structure.sizes)}
    for name in ("kappa", "mae"):
        out[f"{name}_estimate_mean"] = df[f"{name}_estimate"].mean()
        out[f"{name}_bootstrap_mean_mean"] = df[f"{name}_bootstrap_mean"].mean()
        out[f"{name}_shift_mean"] = df[f"{name}_shift"].mean()
        out[f"{name}_shift_se"] = df[f"{name}_shift"].std(ddof=1) / np.sqrt(len(df))
        out[f"{name}_position_mean"] = df[f"{name}_position"].mean()
        out[f"{name}_n_undefined"] = int(df[f"{name}_n_undefined"].sum())
    return out


def scenario_parts(name: str) -> tuple[str, float]:
    structure, rho = name.rsplit("_rho", 1)
    return structure, float(rho)


def rule_met(row: pd.Series) -> bool:
    """Rule of the decision log entry of 2026-11-28, applied to one row."""
    return bool(row["kappa_shift_mean"] < 0
                and abs(row["kappa_shift_mean"]) > 3 * row["kappa_shift_se"]
                and abs(row["mae_shift_mean"]) <= 3 * row["mae_shift_se"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--corpus", default="data/corpus_included.csv")
    p.add_argument("--rubric-dir", default="rubric")
    p.add_argument("--datasets", type=int, default=N_DATASETS)
    p.add_argument("--resamples", type=int, default=N_RESAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--only", nargs="*", default=None, choices=SCENARIOS)
    p.add_argument("--out-dir", default="results/simulation")
    args = p.parse_args()

    base = corpus_structure(args.corpus, args.rubric_dir)
    structures = {"corpus": base}
    structures.update({f"uniform_{n}": uniform_structure(base, n) for n in UNIFORM_SIZES})
    generators = dict(zip(SCENARIOS, (np.random.default_rng(s) for s in
                                      np.random.SeedSequence(args.seed).spawn(len(SCENARIOS)))))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    previous = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()

    rows = []
    for name in (args.only or SCENARIOS):
        structure, rho = scenario_parts(name)
        row = {"scenario": name, "structure": structure, "rho": rho, "seed": args.seed}
        row.update(run_scenario(structures[structure], rho, args.datasets,
                                args.resamples, generators[name]))
        rows.append(row)
        print(f"{name}: kappa shift {row['kappa_shift_mean']:+.4f} "
              f"(SE {row['kappa_shift_se']:.4f}), position {row['kappa_position_mean']:.2f}; "
              f"MAE shift {row['mae_shift_mean']:+.4f} (SE {row['mae_shift_se']:.4f})")
    table = pd.DataFrame(rows)
    if len(previous):
        previous = previous[~previous["scenario"].isin(table["scenario"])]
        table = pd.concat([previous, table], ignore_index=True)
    table["order"] = table["scenario"].map({s: i for i, s in enumerate(SCENARIOS)})
    table = table.sort_values("order").drop(columns="order")
    table.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(table)} rows)")
    ref = table[table["scenario"] == REFERENCE_SCENARIO]
    if len(ref):
        verdict = "met" if rule_met(ref.iloc[0]) else "not met"
        print(f"rule of the decision log entry of 2026-11-28 ({REFERENCE_SCENARIO}): {verdict}")


if __name__ == "__main__":
    main()
