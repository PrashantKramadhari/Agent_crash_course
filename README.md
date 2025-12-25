# AI Hero — Course Agent

Lightweight project used in the AI Agents crash course. It demonstrates ingesting repository markdown, building a small search index, running an interactive agent, logging interactions, and performing offline evaluation with an LLM-based judge.

**Quick summary**
- Ingest markdown from a GitHub repo (`ingestion.py`) and chunk documents (`chunking.py`).
- Initialize search tools (`search.py`) and create a simple agent (`agent.py`).
- Interactive entry point: `main.py` (logs every interaction to `logs/`).
- Offline evaluation: `judge.py` + `scripts/evaluate_single.py` to score saved logs with an LLM.

**Requirements & Environments**
- Primary development venv: `.venv` created for the project. The workspace includes a `.venv` Python executable.
- Conda environment used for LLM/runtime tasks: `llm` (optional). Many helper commands below use `conda run -n llm ...` or `uv run ...` depending on your setup.

**Setup (recommended)**
1. Create or activate a Python environment and install dependencies. The project ships a `pyproject.toml` — use your preferred tool. Example with pip/venv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # if you maintain one, or use poetry/poetry install
```

If you're using the `llm` conda env for LLM requests, ensure it has required packages (openai client, model clients, etc.).

**Running the interactive agent**
1. Start from project root and run:

```bash
python main.py
```

2. Choose dataset (DataTalksClub FAQ or Evidently docs) and follow prompts. The agent logs every interaction into `logs/` as JSON files.

**Logging**
- Logs are written by `log.log_interaction_to_file(...)` into the `logs/` directory. Each file contains agent metadata, system prompt, full message history and timestamps.

**Offline evaluation (LLM as Judge)**
- Evaluate a saved log file with the judge:

```bash
# using the project's CLI script
conda run -n llm python scripts/evaluate_single.py logs/<your_log>.json --model mistral-nemo:12b --save
```

- This will call `judge.evaluate_log(...)`, send the interaction and a checklist prompt to the configured LLM, and optionally save the evaluation JSON to `evaluations/`.

**Configuration**
- `llm.py` reads `LLM_BASE_URL` and `LLM_MODEL_NAME` from environment variables. Set them if you need to point to a local LLM server or change the default model:

```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL_NAME="mistral-nemo:12b"
```

**Testing & CI**
- The repo contains basic tests `test_agent.py` and `test_llm.py`. For deterministic CI evaluation, mock `llm.llm` or add a dry-run mode to `judge.evaluate_log` so LLM calls are not required during automated runs.

**Files of interest**
- `main.py` — interactive entry point (logs interactions).  
- `ingestion.py` — download & parse markdown from GitHub.  
- `chunking.py` — chunking helpers (sliding window, markdown split).  
- `search.py` — search index initialization and query helpers.  
- `agent.py` — agent creation and tool wiring.  
- `log.py` — structured logging helpers.  
- `judge.py` — offline evaluation helper using an LLM.  
- `scripts/evaluate_single.py` — CLI wrapper to evaluate one log file.

**Next steps / Suggestions**
- Persist evaluation results alongside logs for easier analytics (`evaluations/`).  
- Add a `--dry-run` or mock mode for `judge` to speed up CI and unit tests.  
- Improve judge schema to enforce strict structured outputs (Pydantic models) for reliable parsing.

If you want, I can add a short `CONTRIBUTING.md`, a `requirements.txt`, or a batch evaluator script next.

