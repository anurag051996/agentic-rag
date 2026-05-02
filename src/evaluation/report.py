"""
src/evaluation/report.py
─────────────────────────
Runs evaluation over the full golden dataset and produces a report.
Optionally compares Agentic RAG vs Naive (single-shot) RAG.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich import box

from src.evaluation.golden_dataset import GoldenDataset, GoldenSample
from src.evaluation.ragas_evaluator import RAGASEvaluator, MetricResult

logger = logging.getLogger(__name__)
console = Console()


@dataclass
class SampleResult:
    question: str
    answer: str
    ground_truth: str
    metrics: MetricResult
    num_iterations: int = 0    # only for agentic runs


@dataclass
class EvalReport:
    name: str
    samples: List[SampleResult] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    # ── Aggregates ────────────────────────────────────────────────────────

    def avg(self, metric: str) -> float:
        vals = [getattr(s.metrics, metric) for s in self.samples]
        return sum(vals) / len(vals) if vals else 0.0

    def summary(self) -> dict:
        return {
            "faithfulness": round(self.avg("faithfulness"), 4),
            "answer_relevancy": round(self.avg("answer_relevancy"), 4),
            "context_recall": round(self.avg("context_recall"), 4),
            "context_precision": round(self.avg("context_precision"), 4),
            "mean": round(
                (self.avg("faithfulness") + self.avg("answer_relevancy")
                 + self.avg("context_recall") + self.avg("context_precision")) / 4, 4
            ),
        }

    # ── Save ──────────────────────────────────────────────────────────────

    def save(self, output_dir: str = "eval_results") -> Path:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path(output_dir) / f"eval_{self.name}_{ts}.json"
        data = {
            "name": self.name,
            "timestamp": self.timestamp,
            "summary": self.summary(),
            "samples": [
                {
                    "question": s.question,
                    "answer": s.answer,
                    "ground_truth": s.ground_truth,
                    "metrics": s.metrics.as_dict(),
                    "num_iterations": s.num_iterations,
                }
                for s in self.samples
            ],
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        logger.info("Report saved to %s", path)
        return path


# ── Runners ───────────────────────────────────────────────────────────────────

def run_agentic_evaluation(
    dataset: GoldenDataset,
    agent,
    evaluator: RAGASEvaluator,
    report_name: str = "agentic_rag",
) -> EvalReport:
    """
    Evaluate the ReAct agent over the full golden dataset.

    For each sample:
      1. Run the agent → get answer + context chunks
      2. Score all 4 RAGAS metrics
    """
    report = EvalReport(name=report_name)

    for i, sample in enumerate(dataset.samples):
        console.print(f"[dim]Evaluating sample {i + 1}/{len(dataset)}:[/dim] {sample.question[:60]}…")

        agent_resp = agent.run(sample.question)
        contexts = agent_resp.context_chunks

        metrics = evaluator.evaluate(
            question=sample.question,
            answer=agent_resp.answer,
            contexts=contexts,
            ground_truth=sample.ground_truth,
        )

        report.samples.append(SampleResult(
            question=sample.question,
            answer=agent_resp.answer,
            ground_truth=sample.ground_truth,
            metrics=metrics,
            num_iterations=agent_resp.num_iterations,
        ))

    return report


def run_naive_evaluation(
    dataset: GoldenDataset,
    retriever,
    llm_client,
    evaluator: RAGASEvaluator,
    report_name: str = "naive_rag",
) -> EvalReport:
    """
    Evaluate a single-shot (naive) RAG pipeline as a baseline.
    Retrieve once → generate answer → score.
    """
    report = EvalReport(name=report_name)

    _SYSTEM = "Answer using only the provided context. Be concise."
    _USER = "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    for i, sample in enumerate(dataset.samples):
        console.print(f"[dim]Baseline sample {i + 1}/{len(dataset)}:[/dim] {sample.question[:60]}…")

        results = retriever.retrieve(sample.question)
        contexts = [r.text for r in results]
        context_str = "\n\n".join(contexts)

        answer = llm_client.chat(
            system=_SYSTEM,
            user=_USER.format(context=context_str, question=sample.question),
        )

        metrics = evaluator.evaluate(
            question=sample.question,
            answer=answer,
            contexts=contexts,
            ground_truth=sample.ground_truth,
        )

        report.samples.append(SampleResult(
            question=sample.question,
            answer=answer,
            ground_truth=sample.ground_truth,
            metrics=metrics,
            num_iterations=1,
        ))

    return report


# ── Pretty Printing ───────────────────────────────────────────────────────────

def print_report(report: EvalReport) -> None:
    s = report.summary()
    table = Table(title=f"RAGAS Evaluation — {report.name}", box=box.ROUNDED, show_lines=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Score", justify="right", style="bold yellow")
    table.add_row("Faithfulness", f"{s['faithfulness']:.4f}")
    table.add_row("Answer Relevancy", f"{s['answer_relevancy']:.4f}")
    table.add_row("Context Recall", f"{s['context_recall']:.4f}")
    table.add_row("Context Precision", f"{s['context_precision']:.4f}")
    table.add_row("─" * 20, "─" * 10)
    table.add_row("[bold]Mean Score[/bold]", f"[bold green]{s['mean']:.4f}[/bold green]")
    console.print(table)


def print_comparison(agentic: EvalReport, naive: EvalReport) -> None:
    ag, na = agentic.summary(), naive.summary()
    metrics = ["faithfulness", "answer_relevancy", "context_recall", "context_precision", "mean"]

    table = Table(title="Agentic RAG vs Naive RAG", box=box.ROUNDED, show_lines=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Agentic RAG", justify="right")
    table.add_column("Naive RAG", justify="right")
    table.add_column("Δ", justify="right")

    for m in metrics:
        delta = ag[m] - na[m]
        delta_str = f"[green]+{delta:.4f}[/green]" if delta >= 0 else f"[red]{delta:.4f}[/red]"
        label = f"[bold]{m.replace('_', ' ').title()}[/bold]" if m == "mean" else m.replace("_", " ").title()
        table.add_row(label, f"{ag[m]:.4f}", f"{na[m]:.4f}", delta_str)

    console.print(table)
