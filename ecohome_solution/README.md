# EcoHome Energy Advisor

An AI-powered energy optimization agent, built with LangGraph, that helps customers with solar panels, electric vehicles and smart-home devices reduce electricity costs and environmental impact through personalized, data-driven recommendations.

## Project Structure

```
ecohome_solution/
├── models/
│   ├── __init__.py
│   └── energy.py              # SQLAlchemy models: EnergyUsage, SolarGeneration + DatabaseManager
├── data/
│   ├── documents/             # Knowledge base (10 documents, see below)
│   ├── energy_data.db         # SQLite database (created by 01_db_setup.ipynb)
│   ├── vectorstore/           # ChromaDB vector store (created by 02_rag_setup.ipynb)
│   └── evaluation_results.json# Evaluation log (created by 03_run_and_evaluate.ipynb)
├── agent.py                   # LangGraph Energy Advisor agent
├── tools.py                   # Agent tools (weather, pricing, database, RAG, savings)
├── requirements.txt           # Python dependencies
├── 01_db_setup.ipynb          # Database setup and sample data
├── 02_rag_setup.ipynb         # RAG pipeline setup
├── 03_run_and_evaluate.ipynb  # Agent run, test cases and evaluation
└── README.md
```

## Setup

### 1. Environment

Tested with **Python 3.12** (the starter supports 3.11–3.13). Do **not** use Python 3.14+:
`chromadb` depends on `onnxruntime`, which has no wheels for it, so `pip install` fails with
`No matching distribution found for onnxruntime`.

Environments are managed with [uv](https://docs.astral.sh/uv/) (from the repository root):

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r ecohome_solution/requirements.txt
```

Then select the `.venv` (Python 3.12) kernel in Jupyter / VS Code.

The pinned packages come from the starter project. One package was added:

| Package | Version | Why |
|---|---|---|
| matplotlib | 3.10.6 | Charts of usage patterns (notebook 01) and evaluation scores (notebook 03) |

### 2. API key

Create `ecohome_solution/.env` (it is git-ignored):

```bash
VOCAREUM_API_KEY=your_vocareum_api_key_here
# Optional: real weather from Open-Meteo (free, no key) instead of the simulated forecast
# ECOHOME_LIVE_WEATHER=1
```

### 3. Run the notebooks in order (from inside `ecohome_solution/`)

1. **01_db_setup.ipynb**: creates `energy_usage` and `solar_generation` tables and 30 days of sample data (seeded, re-runnable).
2. **02_rag_setup.ipynb**: loads every document in `data/documents/`, splits it into chunks, embeds them and persists a Chroma vector store. It then tests retrieval.
3. **03_run_and_evaluate.ipynb**: runs the agent on 13 test cases and evaluates the responses and tool usage, then displays a report.

Run notebook 01 on the same day as notebook 03. The sample data ends when notebook 01 was run, so older data makes "last 24 hours" questions return nothing.

## Architecture

### Agent (`agent.py`)

A custom LangGraph `StateGraph`:

```
START ──► agent ──(tool calls)──► tools ──► agent
            └──(draft answer)──► review ──(ok)──► END
                                    └──(problems)──► agent
```

- **State schema** `EnergyAdvisorState`: `messages` (with the `add_messages` reducer), `context`, `iterations`, `revisions` and `review_notes`.
- **Nodes**: `agent` (`gpt-4o-mini` with tools bound), `tools` (`ToolNode` with `handle_tool_errors=True`) and `review`, a rule-based check of each draft. It sends a draft back (at most twice) if it cites sources that weren't retrieved, gives $ savings without the calculator, or names off-peak hours without looking them up. Any citation that still can't be verified is removed.
- **Edges**: `START → agent`, then a conditional edge from `agent` to `tools` when the LLM requested tools (otherwise to `review`), `tools → agent`, and a conditional edge from `review` back to `agent` or to `END`.
- **Context awareness**: on every LLM call the system prompt gets a runtime section with the current date and time, the season, a table of the next 7 days with the forecast length each one needs (so "tomorrow" or "Wednesday" can be passed to the tools), a typical weekday for yearly savings, the date range of historical data, and the user context, for example the location.
- **Error handling**: rejects empty instructions or questions, retries LLM calls (`max_retries=3`, 60s timeout), turns tool exceptions into messages the LLM can read, and caps the loop at `max_iterations`, after which the LLM must answer without tools. `GraphRecursionError` and other exceptions are caught and returned as an AI message instead of crashing.
- **Contract**: `Agent(instructions, model="gpt-4o-mini")` and `invoke(question, context)` return the final graph state. `response["messages"][-1].content` is the answer.

### Tools (`tools.py`)

| Tool | Description |
|---|---|
| `get_weather_forecast` | Hourly forecast for 1–7 days: temperature, condition, solar irradiance and **expected solar kWh** for the 5 kW PV system. The data is simulated and deterministic (seeded by location and date), so results are reproducible. Set `ECOHOME_LIVE_WEATHER=1` to use the free Open-Meteo API, with a fallback to simulated data. |
| `get_electricity_prices` | Time-of-use rates for 24 hours. Base price is $0.15/kWh. On weekdays: off-peak 22–06 (×0.6, no demand charge), mid-peak (×1.0) and peak 16–21 (×1.8). Weekends have no peak period. Includes a summary of the cheapest and most expensive hours. |
| `query_energy_usage` | Historical usage by date range or device, with aggregates for each device and the highest-usage hours. |
| `query_solar_generation` | Historical solar production, with the best hours and a breakdown by weather. |
| `get_recent_energy_summary` | Usage compared with generation over the last N hours, including the share covered by solar. |
| `search_energy_tips` | RAG over Chroma. Builds the vector store if it doesn't exist (loading and splitting every `.txt` document); otherwise it loads the existing store. It then runs a similarity search with relevance scores and returns a results dict. |
| `calculate_energy_savings` | Savings from using less energy **and** from load shifting (different before and after prices), with annual $ and CO₂ figures. |

### Knowledge base (`data/documents/`)

There are 2 original documents and 8 added ones: `tip_hvac_optimization`, `tip_smart_home_automation`, `tip_renewable_energy_integration`, `tip_seasonal_energy_management`, `tip_energy_storage_optimization`, `tip_ev_charging`, `tip_time_of_use_pricing` and `tip_pool_pump_and_water_heating`.

## Evaluation (notebook 03)

- **13 test cases** cover EV charging, thermostat and HVAC, appliance scheduling, solar maximization, battery storage, cost savings, historical analysis and seasonal management. Each test case has `expected_tools`, `acceptable_tools` (supporting tools that are fine to use) and `expected_response`.
- **`test_results`** logs every run: the final answer, each tool call with its arguments, status and a preview of the result, the iteration count and the execution time.
- **`evaluate_response()`** uses an LLM-as-a-judge (structured output) to score **accuracy** (checked against the tool data the agent retrieved), **relevance**, **completeness** and **usefulness**, and gives strengths, weaknesses and feedback. A rule-based check also verifies every cited source and caps accuracy at 50% if one was not retrieved. If the judge is unavailable, it falls back to a heuristic.
- **`evaluate_tool_usage()`** scores **appropriateness** (share of the tools called that are relevant), **completeness** (share of the required tools called), reliability (share of calls without errors) and efficiency (no duplicate calls), and gives feedback.
- **`generate_evaluation_report()`** produces overall scores, metric averages, scores by category, how often each tool was used, a per-test table, strengths, weaknesses and recommendations. **`display_evaluation_report()`** renders the report, and a chart visualizes the scores. The full log is saved to `data/evaluation_results.json`.

### Latest results

Run on 2026-12-12 with `gpt-4o-mini` as both the agent and the judge:

| Metric | Score |
|---|---|
| Overall | 0.94 (13 of 13 tests passed) |
| Accuracy / relevance / completeness / usefulness | 0.85 / 0.95 / 0.92 / 0.89 |
| Tool appropriateness / completeness | 0.98 / 1.00 |
| Answers citing unverified sources | 0 (9 before the `review` step was added) |

### Known limitations

- The LLM judge misses some mistakes, so the scores are somewhat optimistic. For example, it gave full marks to an answer that called 10:00-12:00 "off-peak" (it is mid-peak) and to one that misquoted a tip as 10% savings per 1°F (the document says about 1%).
- The `review` step checks that savings come from the calculator, not that the agent gave it sensible inputs.
- The weakest scenario is battery scheduling (0.79).
- Weather, prices and usage history are simulated. The sample data has the EV charging every hour, so its usage is unrealistically high.

A stronger judge model and a check of quoted hours against price periods would be the next improvements.

## Example Questions

- "When should I charge my electric car tomorrow to minimize cost and maximize solar power?"
- "What temperature should I set my thermostat on Wednesday afternoon if electricity prices spike?"
- "Suggest three ways I can reduce energy use based on my usage history."
- "How much can I save by running my dishwasher during off-peak hours?"
- "What's the best time to run my pool pump this week based on the weather forecast?"

## License

This project is for educational purposes as part of the Udacity curriculum.
