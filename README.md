# LLM-based grading of long technical essays: runs through Sign in with ChatGPT

This branch holds the code of the supplementary runs through Sign in with
ChatGPT that Section 6.6 of the Master's thesis *Trustworthy LLM-Based
Assessment of Long Technical Essays: Reliable and Explainable Automated
Grading* (Furkan Aydin, FHNW University of Applied Sciences and Arts
Northwestern Switzerland, 2026) reports. The artefact of the six conditions is
on the branch `main` of this repository. Start there.

## Origin of this branch

This branch is a copy without history of the tag `siwc-freeze-v2` (commit
`f2c6390`, 6 November 2026) of the private development repository. The tag
lies on the branch `feature/siwc-adapter`, which was never merged into the
main line. Every result file of these runs records this commit.

The branch forked from the main line on 31 October 2026. This was before the
tag `experiment-freeze-v2` of the evaluated main runs. The code that this
branch shares with `main` therefore differs from `main` in several files, for
example `schemas.py` and `adapters/base.py`. The branch also still contains
the adapters for Anthropic and Ollama, which the main line removed later. The
copy keeps every file as it was at the tag, so that it shows the code that
produced the results.

## What this branch adds

    src/grading_pipeline/adapters/siwc_auth.py
                    Browser sign-in, credential store and token refresh
    src/grading_pipeline/adapters/openai_siwc_adapter.py
                    Adapter that sends the grading calls through the
                    signed-in ChatGPT plan
    configs/siwc_single_pass_luna.yaml
    configs/siwc_single_pass_astra.yaml
                    Single-pass without RAG, 135 submissions, five
                    repetitions, for GPT-5.6 Luna and GPT-6 Astra
    scripts/siwc_calibration.py
                    Calibration of the usage allowance of a plan with
                    synthetic prompts that contain no corpus text
    tests/test_siwc.py
                    Tests of the sign-in and the adapter (network mocked)

## Running

Python 3.11 or later is required.

    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev,siwc]"
    python -m pytest

Sign in once with the ChatGPT account whose plan the runs should use:

    python -m grading_pipeline.adapters.siwc_auth login
    python -m grading_pipeline.adapters.siwc_auth status

The credentials are stored outside the repository, in
`~/.config/grading-pipeline-siwc` or in the directory that the environment
variable `GRADING_PIPELINE_SIWC_HOME` names. Tokens are never written into a
result file.

The dataset layout and the anonymisation check are the same as on `main`
(see its README). Start a run with

    python -m grading_pipeline.runner.batch_runner configs/siwc_single_pass_luna.yaml

The runner writes the result files under `results/siwc/`. The route accepts
no temperature, no top_p and no cap on output tokens, so the configurations
leave these parameters unset and the provider's defaults apply.

## Evaluation

The results of these runs are evaluated on `main`.
`metrics/siwc_comparison.py` compares them with the runs of GPT-5.6 Luna
through the API in the main runs. Its docstring gives the command.

## What is not included

As on `main`, this copy contains neither the dataset nor the results nor the
texts of the knowledge bases. It also omits the working documents of the
development repository. From `docs/`, it keeps only the two files that the
code of this tag reads: `rag_criteria.yaml` and `image_redactions.yaml`.
Comments in the code that refer to other files under `docs/` or to
"open item N" point to the working documents.
