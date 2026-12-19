# LLM-based grading of long technical essays

This repository contains the research artefact of the Master's thesis
*Trustworthy LLM-Based Assessment of Long Technical Essays: Reliable and
Explainable Automated Grading* (Furkan Aydin, FHNW University of Applied
Sciences and Arts Northwestern Switzerland, 2026).

The thesis states and justifies every design decision. This repository holds
the code, the configuration files and the rubrics, so that readers can inspect
how the artefact works and can run the pipeline on their own data.

## What the artefact does

The pipeline grades long cybersecurity essays (at least 1,000 words) against
a rubric with 60 points and returns a score and a rationale for every
criterion. It implements a 2×3 design with six conditions: three grading
architectures (single-pass, criterion-by-criterion and multi-agent), each with
and without retrieval of reference material (RAG).

The pipeline is a deterministic runner. A configuration file fixes every
prompt, model setting and aggregation rule, and no component changes them at
run time. Every result file stores its provenance: the model version reported
by the provider, the hashes of the prompt and of the configuration, the seed
where supported, the temperature, a timestamp and the git commit. Grading
(`src/grading_pipeline/`) and evaluation (`metrics/`) are separate layers that
do not import from each other.

## Origin of this copy

The branch `main` of this repository is a copy without history of the tag
`analysis-freeze-v2` (commit `828a6ac`) of the private development repository.
In that repository, the GitHub release "Thesis submission (analysis-freeze-v2)"
fixes the state at submission. The first commit of this repository copied the
earlier tag `analysis-freeze-v1` (commit `da6b81e`). The second commit added
the scripts that reproduce the figures of Section 6.5, Tables 41 and 42,
Appendix I and the factual check of rationales. The development repository
added these scripts after `analysis-freeze-v1`. The commits of this public
repository carry later dates than the submitted state.

The evaluated main runs were made under the tag `experiment-freeze-v2`
(commit `cb5c86d`). The grading code, the configuration files and the rubrics
are identical at both tags. The analysis code changed after the main runs,
and `analysis-freeze-v2` fixes the version that produced or reproduces the
reported results.

The supplementary runs through Sign in with ChatGPT (Section 6.6 of the
thesis) used a separate adapter on the branch `feature/siwc-adapter` of the
development repository. That branch was never merged. The branch
`siwc-freeze-v2` of this repository is a copy without history of its tag
`siwc-freeze-v2` (commit `f2c6390`) and has its own README. The results of
these runs are evaluated with `metrics/siwc_comparison.py` on `main`.

## What is not included

- **The dataset.** The essays and the expert grades are student data and are
  not public. The same applies to the files derived from them under `data/`.
- **The results.** The result files contain the rationales of the models,
  which quote the essays.
- **The texts of the knowledge bases.** Only their source lists
  (`knowledge_base/*/SOURCES.md`) and checksums (`MANIFEST.sha256`) are
  included. The texts can be rebuilt from the public sources (see below).
- **The working documents of the development repository**, such as the
  decision log and the list of open items. Comments in the code that refer to
  `docs/decision_log.md`, `docs/pilot_decisions.md`, other files under
  `docs/` or to "open item N" point to these documents. The thesis reports
  the decisions they record. From `docs/`, this copy keeps only the three
  files that the code reads: `rag_criteria.yaml`, `image_redactions.yaml` and
  `rationale_coding_scheme.md`.

The numbers reported in the thesis can therefore not be recomputed from this
repository alone.

## Layout

    configs/        Experiment configurations (pilot steps and main runs)
    rubric/         Eleven machine-readable rubrics, one per term and lab,
                    each summing to 60 points, and _descriptor_audit.csv
    src/grading_pipeline/
      adapters/     Model adapter for OpenAI-compatible APIs
      architectures/  The three grading architectures
      rag/          Retrieval layer of the RAG conditions
      corpus/       Corpus loading, image preparation, anonymisation check
      runner/       Configuration-driven batch runner and provenance
      schemas.py    Pydantic models of configuration, rubric and result
    metrics/        ICC, QWK, MAE, Cohen's Kappa, bootstrap intervals,
                    rationale coding and further analyses (offline)
    scripts/        Corpus filter, rubric generation, knowledge-base tools,
                    pilot and reporting scripts
    knowledge_base/ Source lists and checksums of the two knowledge bases
    docs/           Retrieval criteria, image redactions, coding scheme
    tests/          Unit tests (adapters mocked, no network calls)

## Installation

Python 3.11 or later is required.

    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"            # core and tests
    pip install -e ".[cloud,rag]"      # model API client and retrieval stack

Run the tests with `python -m pytest`. Tests that need the dataset are skipped
when it is not present.

## Using the pipeline

### 1. Data

The runner expects a dataset with the layout of the thesis dataset, by
default at `../data/llm-grading-research-dataset` (`corpus_path` in the
configuration):

    submissions/<term>/<lab_id>/<student_id>/submission.md
    submissions/<term>/<lab_id>/<student_id>/assets/       images, if any
    submissions/<term>/<lab_id>/lab_description.md
    submissions/<term>/<lab_id>/grading_rubric.md
    dataset_manifest.csv
    grades/grades_long.csv

`scripts/filter_corpus.py <dataset_root> <output_dir> [min_words]` applies the
word-count filter and writes `corpus_included.csv`.
`scripts/generate_rubrics.py <dataset_root> <output_dir>` writes one rubric per
term and lab. The runner selects the rubric of a submission by its lab label.

Before essays are sent to a cloud API, run the anonymisation check in
`src/grading_pipeline/corpus/anonymization_check.py` and review its report.

The image preparation in `src/grading_pipeline/corpus/images.py` recombines
images that the dataset export stored as a colour image and a separate mask.
Its thresholds (`DARK_LEVEL`, `MASK_BINARY_SHARE`) were checked on the thesis
dataset only. With a different export, check them before the first run.

### 2. Knowledge bases (RAG conditions only)

`knowledge_base/grc/SOURCES.md` and `knowledge_base/appsec/SOURCES.md` list
every source with its URL and retrieval date. The scripts
`fetch_nvd_entries.py`, `fetch_cwe_entries.py`, `fetch_advisory_text.py` and
`pdf_to_kb_text.py` write the text files, `rebuild_kb_text.py` rebuilds them
from stored downloads, and `python scripts/kb_manifest.py --check` compares
them with the checksums. Which criteria receive retrieval, and from which
source types, is set in `docs/rag_criteria.yaml`.

### 3. Grading runs

Each model block of a configuration names the environment variable that holds
its API key (`api_key_env`, for example `DEEPINFRA_API_KEY`), or the adapter
reads `OPENAI_API_KEY`. Start a run with

    python -m grading_pipeline.runner.batch_runner configs/main.yaml

The runner writes one JSON file per submission, condition and repetition,
as `results/<experiment_id>/<condition_id>/<submission_id>__repNN.json`.
`configs/main.yaml` is the configuration of
the evaluated main runs. The comments in the file name the pilot step or
decision behind each value.

### 4. Evaluation

    python metrics/compute_metrics.py results/<experiment_id> \
        <dataset_root>/grades/grades_long.csv \
        --corpus data/corpus_included.csv --rubric-dir rubric

computes agreement with the expert grades (ICC, MAE, QWK and Cohen's Kappa)
and intra-rater reliability (ICC) with intervals from a stratified paired
bootstrap over submissions. The further scripts in
`metrics/` and `scripts/chapter6_tables.py` and `scripts/appendix_tables.py`
produce the analyses and tables of Chapter 6 and the appendices of the thesis.
