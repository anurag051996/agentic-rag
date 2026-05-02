# Agentic AI Systems: A Technical Overview

## What are AI Agents?

An AI agent is a software system that perceives its environment, reasons about its goals, and takes actions to achieve them — often in an autonomous or semi-autonomous fashion. Unlike traditional RAG systems that follow a fixed retrieve-then-generate pipeline, agents can plan multi-step strategies, use tools, and adapt based on intermediate results.

The key distinction between a chatbot and an agent is **agency**: the ability to decide *which actions to take* and *in what order*, rather than just responding to a single prompt.

---

## The ReAct Framework

ReAct (Reasoning + Acting) is the most widely used agent framework for language model agents. Introduced by Yao et al. at ICLR 2023, it interleaves two key processes:

- **Reasoning (Thought)**: The LLM reasons about the current state of information and what it needs to find out.
- **Acting (Action)**: The LLM calls a tool (e.g., a search function, calculator, or API).

The cycle repeats until the agent decides it has enough information to produce a final answer:

```
Thought → Action → Action Input → Observation → Thought → ...→ Final Answer
```

### Why ReAct Works

ReAct outperforms both chain-of-thought prompting (reasoning without acting) and standard tool use (acting without explicit reasoning) because:

1. The agent can **course-correct** — if a search returns irrelevant results, the next Thought can adjust the strategy.
2. The agent **accumulates context** across multiple tool calls, building a richer picture than a single retrieval can provide.
3. The agent can **decide when it knows enough**, avoiding unnecessary tool calls.

---

## Query Rewriting for Better Retrieval

One of the most impactful improvements in agentic RAG is **query rewriting** — transforming a user's natural language question into a retrieval-optimised query before searching.

### Why Users Write Bad Queries

Users phrase questions conversationally: *"Can you explain how BM25 differs from vector search and when I should use each?"*

This is excellent for a human conversation but suboptimal for a retrieval engine that rewards keyword density and specificity.

A rewritten query might be: *"BM25 sparse retrieval vs dense vector search comparison use cases pros cons"*

### Rewriting Techniques

1. **LLM-based rewriting**: Prompt an LLM to generate a keyword-dense retrieval query. Fast and flexible.
2. **HyDE (Hypothetical Document Embeddings)**: Ask the LLM to generate a hypothetical answer to the question, then embed *that* for retrieval. Surprisingly effective.
3. **Query expansion**: Generate multiple related queries and retrieve for each, then merge results via RRF.
4. **Step-back prompting**: Reframe a specific question as a more general principle-level query.

---

## Tool Design for RAG Agents

The quality of an agent is largely determined by the quality of its tools. Poorly designed tools create ambiguity for the LLM and lead to suboptimal behaviour.

### Principles for Good Tool Design

**1. Clear, discriminative descriptions**
Each tool's description should clearly state when to use it and what it returns. The LLM selects tools based solely on these descriptions, so ambiguity leads to wrong tool selection.

**2. Atomic, single-purpose tools**
Avoid tools that do too much. A `search_and_summarise` tool is harder for the LLM to reason about than separate `hybrid_search` and `summarise` tools.

**3. Predictable output format**
Tools should return consistent, well-structured text. If a tool sometimes returns JSON and sometimes prose, the agent may misinterpret observations.

**4. Graceful error handling**
Tools should never raise unhandled exceptions. Return a descriptive error string instead — the agent can reason about it and try a different approach.

---

## RAGAS: Evaluating RAG Systems

RAGAS (Retrieval Augmented Generation Assessment) is a framework for evaluating RAG pipelines using an **LLM-as-judge** approach. It does not require human-labelled evaluation sets beyond a golden Q&A dataset.

### The Four Core Metrics

**Faithfulness** measures whether every claim in the generated answer is supported by the retrieved context. A perfectly faithful answer contains no hallucinated facts. Score: 0 (fully hallucinated) to 1 (fully grounded).

**Answer Relevancy** measures whether the answer actually addresses the question asked. An answer that is true but off-topic scores low. Score: 0 (completely irrelevant) to 1 (fully on-topic).

**Context Recall** measures whether the retrieved context contains the information needed to produce the ground truth answer. Low recall means the retriever is missing important passages. Score: 0 to 1.

**Context Precision** measures the signal-to-noise ratio of retrieved passages — are they all useful, or are many retrieved chunks irrelevant to the question? Score: 0 (all noise) to 1 (all signal).

### Building a Golden Dataset

A golden dataset is a set of question–ground_truth_answer pairs. It can be:
- **Hand-crafted**: Domain experts write Q&A pairs. Highest quality, most expensive.
- **LLM-generated**: An LLM generates Q&A pairs from document chunks. Fast and scalable, requires review.
- **User-mined**: Real user queries with expert-verified answers. Best for production systems.

---

## Agentic vs Naive RAG: When Does the Agent Help?

The agent adds the most value for:

- **Multi-hop questions** that require synthesising information from multiple passages.
- **Vague or ambiguous questions** where query rewriting significantly improves recall.
- **Complex questions** where a single retrieval pass is insufficient.

For simple factual lookups, naive RAG is often faster and cheaper. The key insight: **agents add latency and cost, so use them where they add measurable quality lift** — which is what RAGAS evaluation helps you determine.

---

## Production Considerations

### Latency
Each tool call adds a round-trip LLM call + retrieval call. A 5-iteration agent might take 5–10 seconds where naive RAG takes 1–2 seconds. Use streaming and async tool execution to minimise perceived latency.

### Cost
Agent loops multiply LLM token consumption. Use a smaller, faster model (e.g., gpt-4o-mini) for the agent's reasoning steps, and optionally a stronger model only for the final answer generation.

### Guardrails
- **Max iteration limit**: Always cap the agent loop to prevent runaway API costs.
- **Tool call audit logs**: Log every tool call and observation for debugging and compliance.
- **Fallback strategy**: If the agent fails to reach a conclusion, fall back to naive RAG rather than returning nothing.
