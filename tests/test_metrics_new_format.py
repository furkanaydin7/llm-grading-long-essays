"""K15 (decision log 2026-11-12): the metrics layer reads result files in the
format of experiment-freeze-v2. The new fields (agent_scores, calls,
retrieved and the new provenance fields) are ignored by load_results."""
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

from grading_pipeline.schemas import (
    AgentCriterionScore,
    CallLog,
    CriterionScore,
    GradingResult,
    Provenance,
    RetrievedChunk,
)

_spec = importlib.util.spec_from_file_location(
    "compute_metrics", Path(__file__).parents[1] / "metrics" / "compute_metrics.py")
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)


def _result():
    return GradingResult(
        experiment_id="main_v2", condition_id="multi_agent_rag_qwen3_8_27b",
        essay_id="26FS-STU-001-01-grc", term="26FS", lab_label="GRC",
        repetition=1, architecture="multi_agent", rag_enabled=True,
        model="Qwen/Qwen3.8-27B",
        criterion_scores=[CriterionScore(criterion_id="C01", score=3,
                                         rationale="[agent 1] r")],
        agent_scores=[AgentCriterionScore(agent=n, criterion_id="C01", score=3,
                                          rationale="r") for n in (1, 2, 3)],
        calls=[CallLog(agent=1, criterion_id="C01", attempt=1,
                       prompt_sha256="0" * 64, client_retries=0)],
        retrieved=[RetrievedChunk(criterion_id="C01", source="nfadp.md",
                                  position=0, sha256="0" * 16)],
        total_score=3, parse_ok=True,
        provenance=Provenance(
            model_version="v", prompt_hash="p", config_hash="c", git_commit="g",
            seed=42, hoster="deepinfra", quantization="bf16", temperature=0.1,
            top_p=1.0, top_k=0, timestamp=datetime.now(timezone.utc),
            git_status="", library_versions={"openai": "3.6.0"},
            knowledge_base_manifest_sha256="0" * 64,
            embedding_model_revision="abc"),
    )


def test_load_results_reads_the_new_format(tmp_path):
    folder = tmp_path / "main_v2" / "multi_agent_rag_qwen3_8_27b"
    folder.mkdir(parents=True)
    (folder / "26FS-STU-001-01-grc__rep01.json").write_text(
        _result().model_dump_json(indent=2), encoding="utf-8")
    (tmp_path / "main_v2" / "_aborts.jsonl").write_text(
        json.dumps({"condition_id": "x"}) + "\n", encoding="utf-8")
    frame = cm.load_results(str(tmp_path / "main_v2"))
    assert len(frame) == 1
    row = frame.iloc[0]
    assert (row["total_score"], row["crit_C01"], row["parse_ok"]) == (3, 3, True)
