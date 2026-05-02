# 🤖 Agentic RAG — ReAct Agent + Query Rewriting + RAGAS Evaluation

> **Day XX of [60-days-genai](https://github.com/your-username/60-days-genai)**  


An **Agentic RAG** system where an LLM agent *decides* when to retrieve, *rewrites* queries for better recall, and *loops* until it has enough context to answer — evaluated end-to-end using RAGAS metrics.

---

## 🧠 Why Agentic RAG?

| Approach | Behaviour | Limitation |
|---|---|---|
| **Naive RAG** | Retrieve once → generate | Brittle; one bad retrieval = bad answer |
| **Hybrid RAG** | Dense + sparse → RRF → generate | Still single-shot retrieval |
| **Agentic RAG** | Reason → rewrite → retrieve → loop → answer | Adaptive; handles multi-hop & vague queries |

The agent uses the **ReAct** (Reasoning + Acting) framework: it interleaves *thought* (reasoning about what it knows) with *action* (calling tools) until it decides it has enough context to give a final answer.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│              ReAct Agent Loop               │
│                                             │
│  ┌──────────┐   ┌──────────┐  ┌─────────┐  │
│  │  Thought │ → │  Action  │→ │  Obs.   │  │
│  └──────────┘   └────┬─────┘  └────┬────┘  │
│       ▲              │              │        │
│       └──────────────┴──────────────┘        │
│                   (loop)                     │
└─────────────────┬───────────────────────────┘
                  │ Tools available:
          ┌───────┼────────────────┐
          ▼       ▼                ▼
   rewrite_query  hybrid_search    final_answer
          │       │
          │       ▼
          │  ┌──────────────────────┐
          │  │    Hybrid Retriever  │
          │  │  (Vector + BM25 + RRF│
          │  └──────────────────────┘
          │
          ▼
   Better query → retrieves more relevant chunks
          │
          ▼
   ┌───────────────────┐
   │  RAGAS Evaluator  │
   │  ├ Faithfulness   │
   │  ├ Answer Relevancy│
   │  ├ Context Recall  │
   │  └ Context Precision│
   └───────────────────┘
```

---

## 📁 Project Structure

```
day-XX-agentic-rag/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── main.py                          # CLI: ingest / query / evaluate / chat
├── config/
│   └── settings.py                  # Centralised config
├── src/
│   ├── ingestion/                   # (same as day-XX-hybrid-rag)
│   │   ├── document_loader.py
│   │   ├── chunker.py
│   │   └── embedder.py
│   ├── retrieval/                   # (same as day-XX-hybrid-rag)
│   │   ├── vector_store.py
│   │   ├── bm25_retriever.py
│   │   └── hybrid_retriever.py
│   ├── agent/
│   │   ├── tools.py                 # Tool definitions & registry
│   │   ├── query_rewriter.py        # LLM-based query rewriting
│   │   └── react_agent.py           # ReAct loop (Thought→Action→Obs)
│   ├── evaluation/
│   │   ├── golden_dataset.py        # Golden Q&A dataset builder
│   │   ├── ragas_evaluator.py       # Faithfulness, Relevancy, Recall, Precision
│   │   └── report.py                # Evaluation report + diff vs baseline
│   └── generation/
│       └── llm_client.py            # Unified OpenAI / Anthropic client
├── data/
│   ├── sample_docs/                 # Drop your docs here
│   └── golden/
│       └── golden_dataset.json      # Ground-truth Q&A pairs for evaluation
├── tests/
│   ├── test_agent.py
│   └── test_evaluation.py
└── notebooks/
    └── demo.ipynb
```

---

## ⚙️ Setup

```bash
# 1. Clone and navigate
git clone https://github.com/your-username/60-days-genai.git
cd 60-days-genai/day-XX-agentic-rag

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env — add your OpenAI or Anthropic API key
```

---

## 🚀 Usage

### Ingest documents
```bash
python main.py ingest --docs-dir data/sample_docs
```

### Single query (agentic mode)
```bash
python main.py query -q "What are the trade-offs between HNSW and IVF indexing?"
```

### Interactive chat
```bash
python main.py chat
```

### Run RAGAS evaluation
```bash
# Evaluate using the bundled golden dataset
python main.py evaluate

# Evaluate with a custom dataset
python main.py evaluate --dataset data/golden/my_dataset.json

# Compare agentic vs naive (single-shot) RAG
python main.py evaluate --compare
```

---

## 📊 RAGAS Metrics Explained

| Metric | What it measures | Range |
|---|---|---|
| **Faithfulness** | Does the answer contain only facts from the retrieved context? (no hallucination) | 0–1 ↑ |
| **Answer Relevancy** | Is the answer on-topic with the question? | 0–1 ↑ |
| **Context Recall** | Did retrieval surface all ground-truth relevant passages? | 0–1 ↑ |
| **Context Precision** | Are the retrieved passages actually useful (low noise)? | 0–1 ↑ |

All four use an **LLM-as-judge** approach — no labelled test set needed beyond the golden Q&A pairs.

---

## 🔁 ReAct Agent Trace Example

```
[Iteration 1]
  Thought: The question asks about HNSW vs IVF. I should search for indexing algorithms.
  Action: hybrid_search("HNSW IVF indexing algorithms comparison")
  Observation: Retrieved 5 chunks about vector indexing...

[Iteration 2]
  Thought: The context covers HNSW well but lacks detail on IVF trade-offs. Let me refine.
  Action: rewrite_query("What are memory and speed trade-offs of IVF index vs HNSW?")
  Observation: Rewritten → "IVF inverted file index memory efficiency speed comparison ANN"

[Iteration 3]
  Action: hybrid_search("IVF inverted file index memory efficiency speed comparison ANN")
  Observation: Retrieved 5 more chunks, now covering IVF in depth.

[Iteration 4]
  Thought: I now have sufficient context to answer comprehensively.
  Action: final_answer("HNSW offers faster search with higher recall but uses significantly more memory...")
```

---

## 🔧 Configuration

| Variable | Default | Description |
|---|---|---|
| `MAX_AGENT_ITERATIONS` | `5` | Max ReAct loops before forced answer |
| `REWRITE_ENABLED` | `true` | Toggle query rewriting |
| `EVAL_DATASET` | `data/golden/golden_dataset.json` | Path to golden Q&A dataset |
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `LLM_MODEL` | `gpt-4o-mini` | LLM model for agent + judge |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📦 Tech Stack

- **Agent framework**: Custom ReAct loop (no LangChain dependency)
- **Retrieval**: ChromaDB + rank-bm25 + RRF (from day-XX-hybrid-rag)
- **Evaluation**: Custom RAGAS-style LLM-as-judge implementation
- **LLM**: OpenAI `gpt-4o-mini` or Anthropic `claude-sonnet-4-20250514`
- **Embeddings**: `sentence-transformers` (all-MiniLM-L6-v2)

---
