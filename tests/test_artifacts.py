from grading_pipeline.corpus.artifacts import select_extracted

HEADER = "# S\n\n- term: 25FS\n\n"


def test_markdown_upload_is_unchanged():
    text = HEADER + "## artifact_001 (md)\n\n# Lab: Classification\n\nbody words\n"
    result = select_extracted(text)
    assert result.text == text
    assert result.artifacts[0].kept == "original"


def test_pdf_keeps_extracted_representation():
    text = (HEADER + "## artifact_001 (pdf)\n\n```text\nalpha beta gamma\n```\n\n"
            "# artifact_001\n\n## Extracted text\n\n```text\nalpha beta gamma\n```\n")
    result = select_extracted(text)
    assert result.text.count("alpha beta gamma") == 1
    assert "## Extracted text" in result.text
    assert result.artifacts[0].kept == "extracted"
    assert result.artifacts[0].overlap == 1.0


def test_spreadsheet_overlap_ignores_table_syntax():
    text = (HEADER + "## artifact_001 (xlsx)\n\n```text\nData Type\tDescription\n"
            "insurance data\tAHV number\n```\n\n# artifact_001\n\n## Sheet: T\n\n"
            "| Data Type | Description |\n| --- | --- |\n| insurance data | AHV number |\n")
    result = select_extracted(text)
    assert result.artifacts[0].kept == "extracted"
    assert result.artifacts[0].overlap >= 0.8
    assert "```text" not in result.text


def test_student_h1_heading_is_not_a_marker():
    text = HEADER + "## artifact_001 (md)\n\n# artifact notes\n\nbody\n"
    assert select_extracted(text).text == text


def test_multiple_artifacts_are_handled_independently():
    text = (HEADER + "## artifact_001 (pdf)\nalpha\n# artifact_001\nalpha\n"
            "## artifact_002 (md)\ngamma\n")
    result = select_extracted(text)
    assert [(a.artifact_id, a.kept) for a in result.artifacts] == [
        ("artifact_001", "extracted"), ("artifact_002", "original")]
    assert result.text.count("alpha") == 1 and "gamma" in result.text


def test_text_without_markers_is_returned_as_is():
    assert select_extracted("plain text\n").text == "plain text\n"


def test_empty_extraction_falls_back_to_original():
    text = (HEADER + "## artifact_001 (pdf)\n\n```text\nreal report words\n```\n\n"
            "# artifact_001\n\n## Extracted text\n\n```text\n```\n")
    result = select_extracted(text)
    assert result.artifacts[0].kept == "original"
    assert "real report words" in result.text


def test_image_link_in_extracted_section_is_kept():
    text = (HEADER + "## artifact_004 (image)\n\n# artifact_004\n\n"
            "![image_001.png](../assets/artifact_004/image_001.png)\n")
    result = select_extracted(text)
    assert result.artifacts[0].kept == "extracted"
    assert "image_001.png" in result.text
