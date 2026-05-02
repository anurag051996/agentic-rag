"""
src/agent/tools.py
───────────────────
Tool definitions available to the ReAct agent.

Each tool has:
  - name        : unique identifier the LLM uses in Action lines
  - description : shown in the system prompt so the LLM knows when to use it
  - func        : callable that the agent executor invokes

Available tools:
  hybrid_search  — retrieve relevant passages for a query
  rewrite_query  — rephrase the query for better retrieval
  final_answer   — signal that the agent has enough context to answer
"""

import logging
from dataclasses import dataclass
from typing import Callable, List, Any

logger = logging.getLogger(__name__)


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., str]

    def run(self, input_str: str) -> str:
        try:
            return self.func(input_str)
        except Exception as e:
            logger.error("Tool '%s' raised: %s", self.name, e)
            return f"[Tool error: {e}]"


class ToolRegistry:
    """Holds all tools and provides lookup by name."""

    def __init__(self, tools: List[Tool]):
        self._tools = {t.name: t for t in tools}

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def descriptions(self) -> str:
        """Format tool descriptions for inclusion in the agent's system prompt."""
        lines = []
        for t in self._tools.values():
            lines.append(f"  {t.name}: {t.description}")
        return "\n".join(lines)

    @property
    def names(self) -> List[str]:
        return list(self._tools.keys())


def build_tool_registry(retriever, llm_client) -> ToolRegistry:
    """
    Factory: wire up concrete tools with their dependencies.

    Args:
        retriever  : HybridRetriever instance
        llm_client : LLMClient instance (used for rewrite_query)
    """
    from src.agent.query_rewriter import QueryRewriter

    rewriter = QueryRewriter(llm_client)

    def hybrid_search(query: str) -> str:
        results = retriever.retrieve(query)
        if not results:
            return "No relevant documents found."
        parts = []
        for i, r in enumerate(results, start=1):
            src = r.metadata.get("source", "unknown")
            parts.append(f"[{i}] (source: {src}, rrf_score: {r.score:.4f})\n{r.text}")
        return "\n\n".join(parts)

    def rewrite_query(query: str) -> str:
        rewritten = rewriter.rewrite(query)
        logger.info("Query rewritten: %r → %r", query[:60], rewritten[:60])
        return f"Rewritten query: {rewritten}"

    def final_answer(answer: str) -> str:
        # Sentinel — the agent loop detects this tool name to stop.
        return answer

    return ToolRegistry([
        Tool(
            name="hybrid_search",
            description=(
                "Retrieve relevant passages from the knowledge base for a given search query. "
                "Use this when you need factual information to answer the question. "
                "Input: the search query string."
            ),
            func=hybrid_search,
        ),
        Tool(
            name="rewrite_query",
            description=(
                "Rewrite a vague or underspecified query into a more precise retrieval query. "
                "Use this before hybrid_search when the original question is ambiguous or too broad. "
                "Input: the original query string."
            ),
            func=rewrite_query,
        ),
        Tool(
            name="final_answer",
            description=(
                "Call this when you have gathered enough context to answer the user's question. "
                "Input: your complete, well-formed answer. This ends the agent loop."
            ),
            func=final_answer,
        ),
    ])
