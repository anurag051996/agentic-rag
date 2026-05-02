"""
tests/test_agent.py
────────────────────
Unit tests for the ReAct agent, parser, query rewriter, and tool registry.
All LLM calls are mocked — no API key needed.
"""

import pytest
from unittest.mock import MagicMock, patch, call

from src.agent.react_agent import ReActAgent, ReActParser, AgentResponse, AgentStep
from src.agent.query_rewriter import QueryRewriter
from src.agent.tools import Tool, ToolRegistry, build_tool_registry
from src.retrieval.vector_store import SearchResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_search_result(text: str, score: float = 0.9) -> SearchResult:
    return SearchResult(chunk_id="id_1", text=text, score=score, metadata={"source": "doc.txt"})


def make_tool_registry(search_fn=None, rewrite_fn=None):
    search_fn = search_fn or (lambda q: f"Result for: {q}")
    rewrite_fn = rewrite_fn or (lambda q: f"Rewritten query: better {q}")
    return ToolRegistry([
        Tool("hybrid_search", "Search docs", search_fn),
        Tool("rewrite_query", "Rewrite query", rewrite_fn),
        Tool("final_answer", "Return answer", lambda x: x),
    ])


def make_agent(llm_responses: list[str], max_iterations: int = 5) -> ReActAgent:
    """Create a ReActAgent with a mocked LLM that returns responses in sequence."""
    mock_llm = MagicMock()
    mock_llm.chat.side_effect = llm_responses
    registry = make_tool_registry()
    return ReActAgent(registry, mock_llm, max_iterations=max_iterations)


# ── ReActParser Tests ─────────────────────────────────────────────────────────

class TestReActParser:
    def test_parses_complete_step(self):
        text = (
            "Thought: I should search for information about RAG.\n"
            "Action: hybrid_search\n"
            "Action Input: retrieval augmented generation overview"
        )
        parser = ReActParser()
        result = parser.parse(text)
        assert result is not None
        thought, action, action_input = result
        assert "search" in thought.lower()
        assert action == "hybrid_search"
        assert "retrieval" in action_input

    def test_parses_final_answer(self):
        text = (
            "Thought: I have enough context to answer.\n"
            "Action: final_answer\n"
            "Action Input: RAG stands for Retrieval Augmented Generation."
        )
        parser = ReActParser()
        result = parser.parse(text)
        assert result is not None
        _, action, answer = result
        assert action == "final_answer"
        assert "RAG" in answer

    def test_returns_none_on_missing_action(self):
        text = "Thought: I am just thinking here with no action."
        parser = ReActParser()
        result = parser.parse(text)
        assert result is None

    def test_parses_action_case_insensitive(self):
        text = "thought: plan\naction: HYBRID_SEARCH\naction input: vector databases"
        parser = ReActParser()
        result = parser.parse(text)
        assert result is not None
        _, action, _ = result
        assert action == "HYBRID_SEARCH"

    def test_parses_multiline_action_input(self):
        text = (
            "Thought: Need detail.\n"
            "Action: hybrid_search\n"
            "Action Input: HNSW vs IVF\nindexing performance memory"
        )
        parser = ReActParser()
        result = parser.parse(text)
        assert result is not None
        _, _, action_input = result
        assert "HNSW" in action_input


# ── ReActAgent Tests ──────────────────────────────────────────────────────────

class TestReActAgent:

    def test_terminates_on_final_answer(self):
        llm_output = (
            "Thought: I have enough context.\n"
            "Action: final_answer\n"
            "Action Input: BM25 is a probabilistic ranking function."
        )
        agent = make_agent([llm_output])
        response = agent.run("What is BM25?")

        assert isinstance(response, AgentResponse)
        assert "BM25" in response.answer
        assert response.num_iterations == 0    # final_answer before any steps recorded

    def test_multi_step_loop(self):
        step1 = (
            "Thought: I should search first.\n"
            "Action: hybrid_search\n"
            "Action Input: BM25 ranking"
        )
        step2 = (
            "Thought: I have enough now.\n"
            "Action: final_answer\n"
            "Action Input: BM25 ranks documents by term frequency."
        )
        agent = make_agent([step1, step2])
        response = agent.run("Explain BM25")

        assert response.num_iterations == 1
        assert len(response.context_chunks) == 1
        assert "BM25 ranks" in response.answer

    def test_rewrite_then_search(self):
        step1 = (
            "Thought: Query is vague. Rewrite first.\n"
            "Action: rewrite_query\n"
            "Action Input: tell me about search"
        )
        step2 = (
            "Thought: Now search with better query.\n"
            "Action: hybrid_search\n"
            "Action Input: better tell me about search"
        )
        step3 = (
            "Thought: Got context.\n"
            "Action: final_answer\n"
            "Action Input: Search is the process of finding relevant documents."
        )
        agent = make_agent([step1, step2, step3])
        response = agent.run("tell me about search")

        assert response.num_iterations == 2
        assert "Search" in response.answer

    def test_max_iterations_forces_answer(self):
        # LLM never calls final_answer — always searches
        infinite_search = (
            "Thought: Search again.\n"
            "Action: hybrid_search\n"
            "Action Input: query"
        )
        # After max iterations, _force_answer is called
        mock_llm = MagicMock()
        # First N calls return search, last call is from _force_answer
        mock_llm.chat.side_effect = [infinite_search] * 3 + ["Forced answer from context."]

        registry = make_tool_registry()
        agent = ReActAgent(registry, mock_llm, max_iterations=3)
        response = agent.run("What is this?")

        assert response.num_iterations == 3
        assert response.answer == "Forced answer from context."

    def test_unknown_tool_records_error_observation(self):
        step1 = (
            "Thought: Try unknown tool.\n"
            "Action: nonexistent_tool\n"
            "Action Input: something"
        )
        step2 = (
            "Thought: Recover.\n"
            "Action: final_answer\n"
            "Action Input: I could not find relevant information."
        )
        agent = make_agent([step1, step2])
        response = agent.run("Any question")

        assert response.steps[0].observation.startswith("[Unknown tool")
        assert "not find" in response.answer

    def test_parse_failure_forces_answer(self):
        # LLM returns garbage that cannot be parsed
        mock_llm = MagicMock()
        mock_llm.chat.side_effect = [
            "This is totally unparseable garbage with no Action field.",
            "Fallback answer text.",
        ]
        registry = make_tool_registry()
        agent = ReActAgent(registry, mock_llm, max_iterations=5)
        response = agent.run("Any question")
        # Should not raise; should have a fallback answer
        assert isinstance(response.answer, str)

    def test_context_chunks_accumulated(self):
        step1 = "Thought: Search.\nAction: hybrid_search\nAction Input: query one"
        step2 = "Thought: Search more.\nAction: hybrid_search\nAction Input: query two"
        step3 = "Thought: Done.\nAction: final_answer\nAction Input: Combined answer."
        agent = make_agent([step1, step2, step3])
        response = agent.run("Multi-search question")
        assert len(response.context_chunks) == 2


# ── QueryRewriter Tests ───────────────────────────────────────────────────────

class TestQueryRewriter:
    def test_returns_rewritten_query(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = "vector database similarity search cosine distance HNSW"
        rewriter = QueryRewriter(mock_llm)
        result = rewriter.rewrite("tell me about vector databases")
        assert result == "vector database similarity search cosine distance HNSW"

    def test_strips_quotes_from_output(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = '"BM25 ranking function term frequency"'
        rewriter = QueryRewriter(mock_llm)
        result = rewriter.rewrite("BM25?")
        assert result == "BM25 ranking function term frequency"

    def test_falls_back_to_original_on_empty_response(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = ""
        rewriter = QueryRewriter(mock_llm)
        result = rewriter.rewrite("original question")
        assert result == "original question"

    def test_falls_back_on_llm_error(self):
        mock_llm = MagicMock()
        mock_llm.chat.side_effect = Exception("API error")
        rewriter = QueryRewriter(mock_llm)
        result = rewriter.rewrite("my question")
        assert result == "my question"


# ── ToolRegistry Tests ────────────────────────────────────────────────────────

class TestToolRegistry:
    def test_get_returns_tool(self):
        registry = make_tool_registry()
        tool = registry.get("hybrid_search")
        assert tool is not None
        assert tool.name == "hybrid_search"

    def test_get_returns_none_for_unknown(self):
        registry = make_tool_registry()
        assert registry.get("nonexistent") is None

    def test_descriptions_contains_all_tools(self):
        registry = make_tool_registry()
        desc = registry.descriptions()
        assert "hybrid_search" in desc
        assert "rewrite_query" in desc
        assert "final_answer" in desc

    def test_tool_run_returns_output(self):
        tool = Tool("test", "desc", lambda x: f"result: {x}")
        assert tool.run("input") == "result: input"

    def test_tool_run_handles_exceptions(self):
        def bad_fn(x):
            raise ValueError("boom")
        tool = Tool("bad", "desc", bad_fn)
        result = tool.run("input")
        assert "Tool error" in result


# ── AgentResponse Tests ───────────────────────────────────────────────────────

class TestAgentResponse:
    def test_trace_contains_all_steps(self):
        response = AgentResponse(
            question="Q",
            answer="A",
            steps=[
                AgentStep(1, "think", "hybrid_search", "q", "obs"),
                AgentStep(2, "done", "final_answer", "A", "A"),
            ],
            context_chunks=["obs"],
        )
        trace = response.trace()
        assert "Iteration 1" in trace
        assert "Iteration 2" in trace
        assert "Final Answer: A" in trace

    def test_num_iterations_equals_steps(self):
        response = AgentResponse(
            question="Q",
            answer="A",
            steps=[AgentStep(1, "t", "a", "i", "o"), AgentStep(2, "t", "a", "i", "o")],
        )
        assert response.num_iterations == 2
