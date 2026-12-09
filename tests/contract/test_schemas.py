"""Contract tests: the guided-decoding schema and metrics block are public interfaces."""

from nyaya.common.schemas import IRACAnswer, SystemQualityMetrics


def test_irac_schema_shape() -> None:
    s = IRACAnswer.model_json_schema()
    assert set(s["required"]) == {"issues", "rule", "application", "conclusion"}
    assert s["properties"]["issues"]["maxItems"] == 3


def test_metrics_fields_stable() -> None:
    assert list(SystemQualityMetrics.model_fields) == [
        "statutory_alignment",
        "citation_grounding_score",
        "citation_existence",
        "irac_compliance",
        "pii_integrity",
        "adapter",
        "base_model",
        "corpus_snapshot",
        "request_id",
    ]
