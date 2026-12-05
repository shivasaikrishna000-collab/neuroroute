# NeuroRoute: Self-Optimizing AI Inference Architecture

NeuroRoute is an adaptive, budget-aware AI inference engine that dynamically constructs and executes a computational DAG for each query instead of routing every prompt through a fixed single model.

## Architecture

```
Input (Text / Image / Audio + Compute Budget)
  → Complexity & Modality Estimator (< 20 ms)
  → Dynamic Model/Tool DAG Generator
  → Async Execution Engine (Multimodal, Hybrid RAG, Tool Sandbox, Tier 1/2/3 Models, Verifier)
  → Multi-Signal Confidence Estimator
  → Early Termination or Budget-Aware Escalation
  → SQLite Telemetry & Contextual Bandit Policy Optimizer
```

### Computational Components
- **Complexity & Modality Estimator** (`backend/estimator.py`): Combines sub-2ms lexical/AST/risk signals with TF-IDF semantic prototype scoring and learned policy weights.
- **Dynamic DAG Generator** (`backend/graph_gen.py`): Synthesizes parallel/serial execution graphs and enforces `max_cost_usd`, `max_latency_ms`, and `max_escalations`.
- **Hybrid RAG Retriever** (`backend/rag.py`): BM25 + TF-IDF cosine hybrid search over an extensible multi-domain knowledge base.
- **Safe Tool Sandbox** (`backend/tools.py`): Deterministic AST-validated arithmetic, quadratic solver, statistical analysis, and compound-interest calculator.
- **Multimodal Preprocessor** (`backend/multimodal.py`): Inspects attached images (via Pillow) and WAV audio metadata/transcripts.
- **Unified Hybrid Model Provider** (`backend/providers.py`): Supports Gemini, OpenAI, and Groq APIs via environment variables (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`) with seamless fallback to a deterministic `local_hybrid` engine.
- **Cross-Model Verifier & Confidence Scorer** (`backend/verifier.py`, `backend/confidence.py`): Evaluates logprobs, RAG citation grounding, deterministic tool checks, and hedging penalties.
- **Self-Optimizing Policy Updater** (`backend/optimizer.py`): Adjusts routing cutoffs and RAG/feature biases from reward telemetry.

## Quick Start

### 1. Start the FastAPI Backend
```powershell
cd C:\Users\USER\.gemini\antigravity\scratch\neuroroute
.\.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000
```
If `frontend/dist` is built, FastAPI also serves the UI directly at `http://127.0.0.1:8000`.

### 2. Start the React/Vite Dev Server (Optional)
```powershell
cd C:\Users\USER\.gemini\antigravity\scratch\neuroroute\frontend
npm run dev
```

### 3. Run Tests
```powershell
.\.venv\Scripts\pytest.exe tests\test_neuroroute.py -v
```
