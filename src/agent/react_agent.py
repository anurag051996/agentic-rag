"""
src/agent/react_agent.py
─────────────────────────
ReAct (Reasoning + Acting) agent loop.

Protocol (strict text format the LLM must follow):
────────────────────────────────────────────────────
Thought: <reasoning about what to do next>
Action: <tool_name>
Action Input: <input string for the tool>
────────────────────────────────────────────────────
After the agent calls `final_answer`, the loop terminates.

References:
    Yao et al. "ReAct: Synergizing Reasoning and Acting in Language Models." ICLR 2023.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

from src.agent.tools import ToolRegistry
from src.generation.llm_client import LLMClient
from config.settings import settings

logger = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an intelligent research assistant that answers questions
using a knowledge base. You reason step-by-step and use tools to gather information
before giving a final answer.

You have access to the following tools:
{tool_descriptions}

STRICT OUTPUT FORMAT — follow this exactly for every step:
Thought: <your reasoning about what to do next>
Action: <one of: {tool_names}>
Action Input: <the input string for the tool>

After receiving an Observation (tool result), continue with another Thought/Action/Action Input.
When you have enough information, call the `final_answer` tool with your complete answer.

Rules:
- Never make up information. Only use what you find in Observations.
- You may call hybrid_search multiple times with different queries.
- Use rewrite_query to improve a query BEFORE searching if needed.
- Always call final_answer to end the loop — do NOT output the answer as plain text.
- Maximum {max_iterations} iterations — if running out, synthesise what you have."""

_INITIAL_USER = """Question: {question}

Begin your reasoning now."""

# ── Dataclasses ───────────────────────────────────────────────────────────────


@dataclass
class AgentStep:
    """Records a single Thought → Action → Observation cycle."""
    iteration: int
    thought: str
    action: str
    action_input: str
    observation: str


@dataclass
class AgentResponse:
    """Final output of the ReAct agent."""
    question: str
    answer: str
    steps: List[AgentStep] = field(default_factory=list)
    context_chunks: List[str] = field(default_factory=list)

    @property
    def num_iterations(self) -> int:
        return len(self.steps)

    def trace(self) -> str:
        """Human-readable trace of all agent steps."""
        lines = [f"Question: {self.question}\n"]
        for s in self.steps:
            lines.append(f"[Iteration {s.iteration}]")
            lines.append(f"  Thought: {s.thought}")
            lines.append(f"  Action: {s.action}")
            lines.append(f"  Action Input: {s.action_input}")
            lines.append(f"  Observation: {s.observation[:300]}{'...' if len(s.observation) > 300 else ''}")
            lines.append("")
        lines.append(f"Final Answer: {self.answer}")
        return "\n".join(lines)


# ── Parser ────────────────────────────────────────────────────────────────────

class ReActParser:
    """Parses Thought / Action / Action Input from LLM output."""

    THOUGHT_RE = re.compile(r"Thought:\s*(.+?)(?=Action:|$)", re.DOTALL | re.IGNORECASE)
    ACTION_RE = re.compile(r"Action:\s*(\w+)", re.IGNORECASE)
    INPUT_RE = re.compile(r"Action Input:\s*(.+?)(?=Thought:|Action:|Observation:|$)", re.DOTALL | re.IGNORECASE)

    def parse(self, text: str) -> Optional[tuple[str, str, str]]:
        """
        Returns (thought, action, action_input) or None if parsing fails.
        """
        thought_m = self.THOUGHT_RE.search(text)
        action_m = self.ACTION_RE.search(text)
        input_m = self.INPUT_RE.search(text)

        if not action_m:
            return None

        thought = thought_m.group(1).strip() if thought_m else ""
        action = action_m.group(1).strip()
        action_input = input_m.group(1).strip() if input_m else ""
        return thought, action, action_input


# ── ReAct Agent ───────────────────────────────────────────────────────────────

class ReActAgent:
    """
    Core ReAct agent loop.

    Usage:
        agent = ReActAgent(tool_registry, llm_client)
        response = agent.run("What are the trade-offs of HNSW vs IVF?")
        print(response.answer)
        print(response.trace())
    """

    FINAL_ANSWER_TOOL = "final_answer"

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm_client: LLMClient,
        max_iterations: int | None = None,
    ):
        self.tools = tool_registry
        self.llm = llm_client
        self.max_iterations = max_iterations or settings.max_agent_iterations
        self.parser = ReActParser()

    def run(self, question: str) -> AgentResponse:
        """Execute the full ReAct loop for a question."""
        logger.info("ReAct agent starting for: %r", question[:80])

        system = _SYSTEM_PROMPT.format(
            tool_descriptions=self.tools.descriptions(),
            tool_names=", ".join(self.tools.names),
            max_iterations=self.max_iterations,
        )

        # Conversation history for multi-turn context
        messages: List[str] = [_INITIAL_USER.format(question=question)]
        steps: List[AgentStep] = []
        context_chunks: List[str] = []

        for i in range(1, self.max_iterations + 1):
            # Build the full conversation text for this iteration
            conversation = "\n\n".join(messages)

            # Ask LLM for next step
            llm_output = self.llm.chat(
                system=system,
                user=conversation,
                temperature=0.0,
                max_tokens=1024,
            )
            logger.debug("[Iter %d] LLM output:\n%s", i, llm_output)

            # Parse the output
            parsed = self.parser.parse(llm_output)
            if not parsed:
                logger.warning("[Iter %d] Parse failed — forcing final answer.", i)
                answer = self._force_answer(question, context_chunks)
                return AgentResponse(
                    question=question,
                    answer=answer,
                    steps=steps,
                    context_chunks=context_chunks,
                )

            thought, action, action_input = parsed

            # ── Terminal condition ─────────────────────────────────────────
            if action.lower() == self.FINAL_ANSWER_TOOL:
                logger.info("Agent finished in %d iteration(s).", i)
                return AgentResponse(
                    question=question,
                    answer=action_input,
                    steps=steps,
                    context_chunks=context_chunks,
                )

            # ── Execute tool ───────────────────────────────────────────────
            tool = self.tools.get(action)
            if tool is None:
                observation = f"[Unknown tool: '{action}'. Available: {', '.join(self.tools.names)}]"
            else:
                observation = tool.run(action_input)
                if action == "hybrid_search":
                    context_chunks.append(observation)

            steps.append(AgentStep(
                iteration=i,
                thought=thought,
                action=action,
                action_input=action_input,
                observation=observation,
            ))

            # Append this step + observation to the conversation
            messages.append(
                f"Thought: {thought}\n"
                f"Action: {action}\n"
                f"Action Input: {action_input}\n"
                f"Observation: {observation}"
            )

        # Max iterations reached — force a final answer from accumulated context
        logger.warning("Max iterations (%d) reached. Synthesising answer.", self.max_iterations)
        answer = self._force_answer(question, context_chunks)
        return AgentResponse(
            question=question,
            answer=answer,
            steps=steps,
            context_chunks=context_chunks,
        )

    def _force_answer(self, question: str, context_chunks: List[str]) -> str:
        """Generate a best-effort answer from whatever context was gathered."""
        if not context_chunks:
            return "I was unable to find sufficient information to answer this question."
        context = "\n\n---\n\n".join(context_chunks)
        return self.llm.chat(
            system="Answer the question using ONLY the provided context. Be concise.",
            user=f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
            temperature=0.0,
        )
