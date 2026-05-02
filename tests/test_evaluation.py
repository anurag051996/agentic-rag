"""
tests/test_evaluation.py
─────────────────────────
Unit tests for the RAGAS evaluator, golden dataset, and report generation.
All LLM calls are mocked.
"""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.evaluation.golden_dataset import GoldenDataset, GoldenSample
from src.evaluation.ragas_evaluator import RAGASEvaluator, MetricResult
from src.evaluation.report import EvalReport, SampleResult, print_report, print_comparison


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_llm(score: float = 0.85, reason: str = "good"):
    """LLM mock that returns a consistent score JSON."""
    mock = MagicMock()
    mock.chat.return_value = json.dumps({"score": score, "reason": reason})
    return mock


def make_sample(question: str = "What is RAG?", gt: str = "RAG retrieves context.") -> GoldenSample:
    return GoldenSample(
        question=question,
        ground_truth=gt,
        ground_truth_contexts=["RAG combines retrieval and generation."],
    )


def make_metric(f=0.9, ar=0.85, cr=0.8, cp=0.75) -> MetricResult:
    return MetricResult(faithfulness=f, answer_relevancy=ar, context_recall=cr, context_precision=cp)


# ── MetricResult Tests ────────────────────────────────────────────────────────

class TestMetricResult:
    def test_mean_is_average_of_four(self):
        m = MetricResult(faithfulness=1.0, answer_relevancy=0.8, context_recall=0.6, context_precision=0.4)
        assert abs(m.mean - 0.7) < 1e-6

    def test_as_dict_has_all_keys(self):
        m = make_metric()
        d = m.as_dict()
        assert set(d.keys()) == {"faithfulness", "answer_relevancy", "context_recall", "context_precision", "mean"}

    def test_as_dict_rounds_to_4dp(self):
        m = MetricResult(0.123456, 0.987654, 0.5, 0.5)
        d = m.as_dict()
        assert d["faithfulness"] == 0.1235


# ── RAGASEvaluator Tests ──────────────────────────────────────────────────────

class TestRAGASEvaluator:
    def test_returns_metric_result(self):
        llm = make_llm(score=0.9)
        evaluator = RAGASEvaluator(llm)
        result = evaluator.evaluate(
            question="What is BM25?",
            answer="BM25 is a ranking function.",
            contexts=["BM25 stands for Best Match 25."],
            ground_truth="BM25 is a probabilistic ranking algorithm.",
        )
        assert isinstance(result, MetricResult)
        assert 0.0 <= result.faithfulness <= 1.0

    def test_calls_llm_four_times(self):
        llm = make_llm(score=0.8)
        evaluator = RAGASEvaluator(llm)
        evaluator.evaluate("q", "a", ["context"], "ground truth")
        assert llm.chat.call_count == 4

    def test_clamps_score_to_unit_interval(self):
        llm = MagicMock()
        llm.chat.return_value = json.dumps({"score": 1.5, "reason": "too high"})
        evaluator = RAGASEvaluator(llm)
        result = evaluator.evaluate("q", "a", ["c"], "gt")
        assert result.faithfulness == 1.0

    def test_scores_zero_on_parse_failure(self):
        llm = MagicMock()
        llm.chat.return_value = "This is not valid JSON at all"
        evaluator = RAGASEvaluator(llm)
        result = evaluator.evaluate("q", "a", ["c"], "gt")
        assert result.faithfulness == 0.0

    def test_no_ground_truth_skips_recall_and_precision(self):
        llm = make_llm(score=0.9)
        evaluator = RAGASEvaluator(llm)
        result = evaluator.evaluate("q", "a", ["c"], ground_truth="")
        # Only faithfulness + relevancy should be scored (2 calls)
        assert llm.chat.call_count == 2
        assert result.context_recall == 0.0
        assert result.context_precision == 0.0

    def test_empty_contexts_handled(self):
        llm = make_llm(score=0.5)
        evaluator = RAGASEvaluator(llm)
        # Should not raise
        result = evaluator.evaluate("q", "a", contexts=[], ground_truth="gt")
        assert isinstance(result, MetricResult)


# ── GoldenDataset Tests ───────────────────────────────────────────────────────

class TestGoldenDataset:
    def test_save_and_load_roundtrip(self, tmp_path):
        samples = [make_sample("Q1", "A1"), make_sample("Q2", "A2")]
        ds = GoldenDataset(samples)
        path = str(tmp_path / "test.json")
        ds.save(path)

        loaded = GoldenDataset.load(path)
        assert len(loaded) == 2
        assert loaded.samples[0].question == "Q1"
        assert loaded.samples[1].ground_truth == "A2"

    def test_len_and_iter(self):
        ds = GoldenDataset([make_sample(), make_sample()])
        assert len(ds) == 2
        count = sum(1 for _ in ds)
        assert count == 2

    def test_generate_calls_llm_per_chunk(self):
        from src.ingestion.chunker import Chunk
        chunks = [
            Chunk(f"id_{i}", f"Chunk text {i} about topic {i}.", {"source": f"doc_{i}.txt"})
            for i in range(3)
        ]
        mock_llm = MagicMock()
        mock_llm.chat.return_value = json.dumps({
            "question": "What is this?",
            "answer": "This is chunk content."
        })
        ds = GoldenDataset.generate(chunks, mock_llm, n=3)
        assert len(ds) == 3
        assert mock_llm.chat.call_count == 3

    def test_generate_skips_bad_json(self):
        from src.ingestion.chunker import Chunk
        chunks = [Chunk("id_0", "Some text about RAG.", {})]
        mock_llm = MagicMock()
        mock_llm.chat.return_value = "Not valid JSON"
        ds = GoldenDataset.generate(chunks, mock_llm, n=1)
        # Bad JSON → sample skipped → empty dataset
        assert len(ds) == 0


# ── EvalReport Tests ──────────────────────────────────────────────────────────

class TestEvalReport:
    def _make_report(self, n: int = 3) -> EvalReport:
        report = EvalReport(name="test")
        for i in range(n):
            report.samples.append(SampleResult(
                question=f"Q{i}",
                answer=f"A{i}",
                ground_truth=f"GT{i}",
                metrics=make_metric(f=0.8 + i * 0.05, ar=0.7, cr=0.75, cp=0.65),
            ))
        return report

    def test_summary_returns_dict_with_correct_keys(self):
        report = self._make_report()
        s = report.summary()
        assert set(s.keys()) == {"faithfulness", "answer_relevancy", "context_recall", "context_precision", "mean"}

    def test_avg_computes_correctly(self):
        report = EvalReport(name="r")
        report.samples = [
            SampleResult("q", "a", "gt", MetricResult(1.0, 1.0, 1.0, 1.0)),
            SampleResult("q", "a", "gt", MetricResult(0.0, 0.0, 0.0, 0.0)),
        ]
        assert report.avg("faithfulness") == 0.5

    def test_save_creates_json_file(self, tmp_path):
        report = self._make_report()
        with patch("src.evaluation.report.Path") as mock_path:
            mock_path.return_value.__truediv__.return_value = tmp_path / "test.json"
            mock_path.return_value.mkdir = MagicMock()
            path = report.save(str(tmp_path))
        # File was written
        json_files = list(tmp_path.glob("*.json"))
        assert len(json_files) == 1
        data = json.loads(json_files[0].read_text())
        assert "summary" in data
        assert len(data["samples"]) == 3
