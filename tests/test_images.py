"""Unit tests for image support (P2, open item 16).

No network: adapters are fakes that record what each call received. Images
are tiny PNG files written to a temporary directory.
"""
import base64
import json
from types import SimpleNamespace

import pytest

from grading_pipeline.adapters.base import CompletionResult, ImageInput, ModelAdapter
from grading_pipeline.adapters.openai_adapter import OpenAIAdapter
from grading_pipeline.architectures import multi_agent as ma
from grading_pipeline.architectures.base import IMAGE_NOTE, IMAGE_SCOPE_NOTE
from grading_pipeline.architectures.criterion_by_criterion import (
    CriterionByCriterionGrader,
)
from grading_pipeline.architectures.single_pass import SinglePassGrader
from grading_pipeline.corpus.loader import image_paths_in
from grading_pipeline.runner.batch_runner import cap_images, images_for
from grading_pipeline.runner.provenance import make_provenance
from grading_pipeline.schemas import (
    ExperimentConfig,
    ImageConfig,
    ModelConfig,
    MultiAgentConfig,
    Rubric,
    RubricCriterion,
)

# 1x1 transparent PNG
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


def _config(seed=42):
    return ModelConfig(provider="openai", model="m", hoster="test", seed=seed,
                       temperature=0.1)


class _RecordingAdapter(ModelAdapter):
    """Answers every call validly and records the prompt and images."""

    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def _answer(self, user_prompt):
        if "Criterion:" in user_prompt:
            tail = user_prompt.split("Criterion:")[-1]
            cid = "C01" if '"criterion_id": "C01"' in tail else "C02"
            body = {"criterion_id": cid, "score": 1, "rationale": "r"}
        else:
            body = {"criterion_scores": [
                {"criterion_id": "C01", "score": 1, "rationale": "r"},
                {"criterion_id": "C02", "score": 1, "rationale": "r"},
            ]}
        return CompletionResult(json.dumps(body), "fake-1")

    def complete(self, system_prompt, user_prompt):
        self.calls.append((user_prompt, []))
        return self._answer(user_prompt)

    def complete_with_images(self, system_prompt, user_prompt, images):
        self.calls.append((user_prompt, list(images)))
        return self._answer(user_prompt)


def _rubric(flag_c01=True):
    return Rubric(rubric_id="25FS_iot-security", title="t", criteria=[
        RubricCriterion(criterion_id="C01", name="diagram", description="d",
                        max_points=5, requires_image_analysis=flag_c01),
        RubricCriterion(criterion_id="C02", name="text", description="d",
                        max_points=5),
    ])


@pytest.fixture
def images(tmp_path):
    paths = []
    for i in (1, 2, 3):
        p = tmp_path / "assets" / f"image_00{i}.png"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(PNG + bytes([i]))  # distinct content, distinct hash
        paths.append(p)
    return [ImageInput.from_path(p) for p in paths]


# -- rubric and config -------------------------------------------------------

def test_flag_is_not_serialised_into_the_prompt_rubric():
    rubric = _rubric()
    assert rubric.criteria[0].requires_image_analysis is True
    assert "requires_image_analysis" not in rubric.model_dump_json()
    assert "requires_image_analysis" not in rubric.criteria[0].model_dump_json()


def test_flag_defaults_to_false_when_absent_from_the_json():
    c = RubricCriterion(criterion_id="C01", name="n", description="d", max_points=1)
    assert c.requires_image_analysis is False


def test_images_are_disabled_by_default():
    cfg = ExperimentConfig(experiment_id="e", corpus_path="c", rubric_dir="r",
                           conditions=[])
    assert cfg.images.enabled is False
    assert cfg.images.max_per_call is None
    assert '"images"' in cfg.model_dump_json()  # part of the config hash


# -- loader -----------------------------------------------------------------

def test_image_paths_follow_link_order_and_skip_duplicates(tmp_path):
    for name in ("a.png", "b.png"):
        (tmp_path / "assets").mkdir(exist_ok=True)
        (tmp_path / "assets" / name).write_bytes(PNG)
    text = ("intro ![b.png](assets/b.png) middle ![a.png](assets/a.png) "
            "again ![b.png](assets/b.png)")
    paths = image_paths_in(text, tmp_path)
    assert [p.split("/")[-1] for p in paths] == ["b.png", "a.png"]


def test_missing_linked_image_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        image_paths_in("![x](assets/x.png)", tmp_path)


def test_text_without_links_has_no_images(tmp_path):
    assert image_paths_in("plain text [not an image](x.md)", tmp_path) == []


# -- runner selection -------------------------------------------------------

def _sub(n):
    return SimpleNamespace(image_paths=[f"/x/{i}.png" for i in range(n)])


def test_images_only_for_rubrics_with_a_flagged_criterion():
    on = ImageConfig(enabled=True)
    assert images_for(_sub(3), _rubric(flag_c01=True), on) == [
        "/x/0.png", "/x/1.png", "/x/2.png"]
    assert images_for(_sub(3), _rubric(flag_c01=False), on) == []


def test_images_disabled_or_absent_give_none():
    assert images_for(_sub(3), _rubric(), ImageConfig(enabled=False)) == []
    assert images_for(_sub(0), _rubric(), ImageConfig(enabled=True)) == []


def test_cap_keeps_the_first_images_in_link_order():
    cfg = ImageConfig(enabled=True, max_per_call=2)
    assert images_for(_sub(5), _rubric(), cfg) == [f"/x/{i}.png" for i in range(5)]
    assert cap_images(["a", "b", "c"], cfg) == ["a", "b"]
    assert cap_images(["a", "b", "c"], ImageConfig(enabled=True)) == ["a", "b", "c"]


# -- architectures ----------------------------------------------------------

def _grade(grader_cls, images, n_total=None, flag=True):
    adapter = _RecordingAdapter(_config())
    grader = grader_cls(adapter, _rubric(flag_c01=flag))
    grader.set_repetition(42, 1)
    if images:
        grader.set_images(images, n_total if n_total is not None else len(images))
    out = grader.grade("e1", "essay ![i](assets/image_001.png) text", "task")
    return adapter, grader, out


def test_cbc_attaches_images_only_to_the_flagged_criterion(images):
    adapter, grader, out = _grade(CriterionByCriterionGrader, images)
    assert out.parse_ok
    (p1, img1), (p2, img2) = adapter.calls
    assert '"criterion_id": "C01"' in p1.split("Criterion:")[-1]
    assert img1 == images and "Images: 3 images from the essay" in p1
    assert img2 == [] and "Images:" not in p2
    assert grader.sent_image_hashes() == [i.sha256 for i in images]


def test_cbc_prompt_without_images_is_unchanged(images):
    with_imgs, _, _ = _grade(CriterionByCriterionGrader, images)
    without, _, _ = _grade(CriterionByCriterionGrader, [])
    # The unflagged criterion's prompt is byte-identical in both runs, and the
    # flagged one differs only by the appended note.
    assert with_imgs.calls[1][0] == without.calls[1][0]
    note = IMAGE_NOTE.format(n_attached=3, n_total=3)
    assert with_imgs.calls[0][0] == without.calls[0][0] + note


def test_single_pass_attaches_images_and_names_the_criteria(images):
    adapter, grader, out = _grade(SinglePassGrader, images, n_total=5)
    assert out.parse_ok
    [(prompt, sent)] = adapter.calls
    assert sent == images
    assert prompt.endswith(
        IMAGE_NOTE.format(n_attached=3, n_total=5)
        + IMAGE_SCOPE_NOTE.format(criterion_ids="C01")
    )


def test_single_pass_sends_no_images_without_a_flagged_criterion(images):
    adapter, grader, _ = _grade(SinglePassGrader, images, flag=False)
    [(prompt, sent)] = adapter.calls
    assert sent == [] and "Images:" not in prompt
    assert grader.sent_image_hashes() == []


def test_retry_keeps_the_images(images):
    class FailOnce(_RecordingAdapter):
        def complete_with_images(self, s, u, imgs):
            self.calls.append((u, list(imgs)))
            if len(self.calls) == 1:
                return CompletionResult("not json", "fake-1")
            return self._answer(u)

    adapter = FailOnce(_config())
    grader = SinglePassGrader(adapter, _rubric())
    grader.set_repetition(42, 1)
    grader.set_images(images, 3)
    out = grader.grade("e1", "essay", "task")
    assert out.parse_ok and len(adapter.calls) == 2
    assert adapter.calls[0] == adapter.calls[1]


def test_multi_agent_passes_images_to_every_agent(images, monkeypatch):
    monkeypatch.setattr(ma, "build_adapter", lambda cfg: _RecordingAdapter(cfg))
    grader = ma.MultiAgentGrader(_RecordingAdapter(_config()), _rubric(),
                                 MultiAgentConfig(n_agents=3))
    grader.set_repetition(42, 1)
    grader.set_images(images, 3)
    out = grader.grade("e1", "essay", "task")
    assert out.parse_ok
    for agent in grader.agents:
        sent = [imgs for _, imgs in agent.adapter.calls]
        assert sent == [images, []]  # C01 with images, C02 without
    assert grader.sent_image_hashes() == [i.sha256 for i in images]


def test_text_only_adapter_refuses_images(images):
    class TextOnly(ModelAdapter):
        def complete(self, s, u):
            return CompletionResult("{}", "x")

    with pytest.raises(NotImplementedError):
        TextOnly(_config()).complete_with_images("s", "u", images)


# -- adapter message format and provenance ---------------------------------

def test_openai_messages_without_images_are_plain_strings():
    msgs = OpenAIAdapter.messages("sys", "user")
    assert msgs == [{"role": "system", "content": "sys"},
                    {"role": "user", "content": "user"}]


def test_openai_messages_with_images_use_data_urls_in_order(images):
    msgs = OpenAIAdapter.messages("sys", "user", images[:2])
    parts = msgs[1]["content"]
    assert parts[0] == {"type": "text", "text": "user"}
    urls = [p["image_url"]["url"] for p in parts[1:]]
    assert len(urls) == 2
    assert all(u.startswith("data:image/png;base64,") for u in urls)
    assert base64.b64decode(urls[0].split(",", 1)[1]) == images[0].read_bytes()


def test_unsupported_image_type_raises(tmp_path):
    p = tmp_path / "x.emf"
    p.write_bytes(b"x")
    with pytest.raises(ValueError):
        ImageInput.from_path(p)


def test_provenance_records_image_hashes(images):
    prov = make_provenance("v", "p", "c", _config(),
                           image_hashes=[i.sha256 for i in images])
    assert prov.image_hashes == [i.sha256 for i in images]
    assert make_provenance("v", "p", "c", _config()).image_hashes == []
