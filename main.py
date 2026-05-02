"""
main.py
────────
CLI entrypoint for the Agentic RAG pipeline.

Commands:
    ingest    — Load docs, chunk, embed, build BM25 index
    query     — Run a single question through the ReAct agent
    chat      — Interactive REPL mode
    evaluate  — RAGAS evaluation over the golden dataset
    generate  — Auto-generate a golden dataset from ingested docs
"""

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from config.settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
console = Console()


# ── Pipeline Factory ──────────────────────────────────────────────────────────

def build_agent():
    """Construct the full agent stack."""
    from src.ingestion.embedder import Embedder
    from src.retrieval.vector_store import VectorStore
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.generation.llm_client import LLMClient
    from src.agent.tools import build_tool_registry
    from src.agent.react_agent import ReActAgent

    settings.validate()
    embedder = Embedder()
    vector_store = VectorStore(embedder)
    bm25 = BM25Retriever()
    bm25.load()
    retriever = HybridRetriever(vector_store, bm25)
    llm = LLMClient()
    tools = build_tool_registry(retriever, llm)
    agent = ReActAgent(tools, llm)
    return agent, retriever, llm


# ── Command: ingest ───────────────────────────────────────────────────────────

def cmd_ingest(args):
    console.rule("[bold green]📥 Ingestion")
    from src.ingestion.document_loader import DocumentLoader
    from src.ingestion.chunker import RecursiveChunker
    from src.ingestion.embedder import Embedder
    from src.retrieval.vector_store import VectorStore
    from src.retrieval.bm25_retriever import BM25Retriever

    loader = DocumentLoader(args.docs_dir)
    docs = loader.load()
    console.print(f"✅ Loaded [bold]{len(docs)}[/bold] document(s)")

    chunker = RecursiveChunker(chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    chunks = chunker.split(docs)
    console.print(f"✅ Created [bold]{len(chunks)}[/bold] chunks")

    embedder = Embedder()
    vs = VectorStore(embedder)
    if args.reset:
        vs.reset()
    vs.add_chunks(chunks)
    console.print(f"✅ VectorStore: [bold]{vs.count()}[/bold] docs")

    bm25 = BM25Retriever()
    bm25.build(chunks)
    console.print("✅ BM25 index built")
    console.rule("[bold green]✅ Done")


# ── Command: query ────────────────────────────────────────────────────────────

def cmd_query(args):
    agent, _, _ = build_agent()
    _run_query(agent, args.question, verbose=args.verbose)


def _run_query(agent, question: str, verbose: bool = False):
    console.rule("[bold blue]🤖 Agentic RAG")
    console.print(f"[bold]Q:[/bold] {question}\n")

    with console.status("Agent thinking…"):
        response = agent.run(question)

    if verbose:
        console.print(Panel(
            response.trace(),
            title="[dim]Agent Trace[/dim]",
            border_style="dim",
            padding=(0, 1),
        ))

    console.print(Panel(
        response.answer,
        title=f"[bold green]Answer[/bold green] [dim](after {response.num_iterations} iteration(s))[/dim]",
        border_style="green",
        padding=(1, 2),
    ))


# ── Command: chat ─────────────────────────────────────────────────────────────

def cmd_chat(args):
    console.rule("[bold magenta]💬 Agentic RAG Chat")
    console.print("Type your question and press Enter. Type [bold]exit[/bold] to quit.\n")
    agent, _, _ = build_agent()
    while True:
        try:
            q = console.input("[bold yellow]You:[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye![/dim]")
            break
        _run_query(agent, q, verbose=args.verbose)
        console.print()


# ── Command: evaluate ─────────────────────────────────────────────────────────

def cmd_evaluate(args):
    from src.evaluation.golden_dataset import GoldenDataset
    from src.evaluation.ragas_evaluator import RAGASEvaluator
    from src.evaluation.report import (
        run_agentic_evaluation, run_naive_evaluation,
        print_report, print_comparison,
    )

    console.rule("[bold yellow]📊 RAGAS Evaluation")

    dataset_path = args.dataset or settings.eval_dataset
    if not Path(dataset_path).exists():
        console.print(f"[red]Golden dataset not found at {dataset_path}[/red]")
        console.print("Run [bold]python main.py generate[/bold] first to create one.")
        sys.exit(1)

    dataset = GoldenDataset.load(dataset_path)
    console.print(f"Loaded [bold]{len(dataset)}[/bold] golden Q&A pairs")

    agent, retriever, llm = build_agent()
    evaluator = RAGASEvaluator(llm)

    # Agentic RAG evaluation
    console.rule("[cyan]Running Agentic RAG")
    agentic_report = run_agentic_evaluation(dataset, agent, evaluator)
    print_report(agentic_report)
    path = agentic_report.save()
    console.print(f"[dim]Saved to {path}[/dim]\n")

    if args.compare:
        # Naive baseline
        console.rule("[cyan]Running Naive RAG Baseline")
        naive_report = run_naive_evaluation(dataset, retriever, llm, evaluator)
        print_report(naive_report)
        naive_report.save()

        # Side-by-side comparison
        console.rule("[bold]📊 Comparison")
        print_comparison(agentic_report, naive_report)


# ── Command: generate (golden dataset) ───────────────────────────────────────

def cmd_generate(args):
    from src.ingestion.document_loader import DocumentLoader
    from src.ingestion.chunker import RecursiveChunker
    from src.evaluation.golden_dataset import GoldenDataset
    from src.generation.llm_client import LLMClient

    console.rule("[bold yellow]🏗️  Generating Golden Dataset")
    settings.validate()

    loader = DocumentLoader(args.docs_dir)
    docs = loader.load()
    chunker = RecursiveChunker(chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    chunks = chunker.split(docs)

    llm = LLMClient()
    dataset = GoldenDataset.generate(chunks, llm, n=args.n)
    dataset.save(args.output)
    console.print(f"✅ Golden dataset saved to [bold]{args.output}[/bold] ({len(dataset)} samples)")


# ── CLI Wiring ────────────────────────────────────────────────────────────────

def build_parser():
    parser = argparse.ArgumentParser(prog="agentic-rag", description="Agentic RAG + RAGAS Evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p = sub.add_parser("ingest", help="Ingest documents")
    p.add_argument("--docs-dir", default="data/sample_docs")
    p.add_argument("--reset", action="store_true")

    # query
    p = sub.add_parser("query", help="Ask a single question")
    p.add_argument("--question", "-q", required=True)
    p.add_argument("--verbose", "-v", action="store_true", help="Print agent trace")

    # chat
    p = sub.add_parser("chat", help="Interactive chat mode")
    p.add_argument("--verbose", "-v", action="store_true")

    # evaluate
    p = sub.add_parser("evaluate", help="Run RAGAS evaluation")
    p.add_argument("--dataset", default=None, help="Path to golden dataset JSON")
    p.add_argument("--compare", action="store_true", help="Also run naive RAG baseline")

    # generate
    p = sub.add_parser("generate", help="Auto-generate golden dataset from docs")
    p.add_argument("--docs-dir", default="data/sample_docs")
    p.add_argument("--n", type=int, default=20, help="Number of Q&A pairs to generate")
    p.add_argument("--output", default="data/golden/golden_dataset.json")

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    {
        "ingest": cmd_ingest,
        "query": cmd_query,
        "chat": cmd_chat,
        "evaluate": cmd_evaluate,
        "generate": cmd_generate,
    }[args.command](args)
