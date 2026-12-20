# Swiggy Care Copilot

## Overview
A CPU-only simulation of post-delivery refund screening, six-queue ticket routing and policy assistance. No affiliation with Swiggy. All records and policies are synthetic.

## Setup
Use Python 3.12 in a fresh virtual environment. From the repository root, activate the environment and run

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Allow a first download of sentence-transformers/all-MiniLM-L6-v2 or point CARE_ENCODER to a local copy. No API keys. Only load trusted model files.

## How to reproduce
Run in order from the root. Skip generation to use the committed raw snapshot. Regenerate in a fresh copy to compare bytes.

```sh
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.rag
python -m src.agent
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

In a second activated terminal run `python -m src.verify` while the server is running.

## Repository layout
- data/raw holds generator outputs. Derived tables and vectors live in data/processed.
- src contains reusable pipelines and report generators. app.py serves the four routes.
- models holds weights and the registry. prompts contains the static instructions.
- docs contains the measured reports. notebooks is reserved for exploration.

## Versions used
Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3. See requirements.txt for pins. All random training and splits use seed 42. The supplied generator uses 2604.

The measured Linux run used the CPU distributions of PyTorch 2.8.0 and XGBoost 3.1.2 (xgboost-cpu). The cross-platform requirements use the same XGBoost release. The generator produced 4,080 rows including 80 duplicates, 4,000 unique purchases from 1,048 customers, 427 requests and 900 tickets. Use a fresh server after training because models and lookups are cached. CPU scheduling, timings, serialization and floating-point results may vary.

## Results summary
| System | Metric | Measured result |
|---|---|---|
| Tuned XGBoost | Training five-fold mean ROC AUC | 0.775290 |
| Tuned XGBoost | Test ROC AUC | 0.793731 |
| Tuned XGBoost at 0.50 | Precision / recall / F1 | 0.944444 / 0.200000 / 0.330097 |
| Tuned XGBoost at 0.20 | Precision / recall / F1 | 0.38614 / 0.45882 / 0.41935 |
| TF-IDF logistic | Test macro-F1 | 0.95005 |
| MiniLM MLP | Test macro-F1 | 0.97777 |
| Keyword | hit@1 / hit@3 | 5/12 (41.67%) / 8/12 (66.67%) |
| Policy sections | hit@1 / hit@3 | 10/12 (83.33%) / 11/12 (91.67%) |
| Fixed windows | hit@1 / hit@3 | 10/12 (83.33%) / 11/12 (91.67%) |

At the chosen threshold, 101 orders enter review. Of these, 39 led to a request. Another 46 requests were missed. The assumed cost is INR 6,450 on 800 held-out orders. See docs/modelling_report.md, docs/text_report.md and docs/rag_report.md for the underlying tables.

## Model card
**Use.** Rank completed synthetic orders for proactive care, route English tickets and quote a simulated handbook. The score predicts a request. It cannot establish eligibility, fraud, or the effect of a proactive call. Use the probability only to prioritize a human review. A person must verify high-risk decisions, disputes and any rejection. The software never moves money.

**Data and limitations.** Orders cover January to June 2026. An order split can put the same customer on both sides. Cleaning and segmentation use the full snapshot. The threshold and router were selected on their test sets as requested. Repeated ticket templates may inflate scores. Short questions can retrieve an unrelated rule, as seen for waiting and escalation. Three successful out-of-scope refusals do not establish safety. Session memory is process-local, unauthenticated and lost on restart. Use synthetic inputs on localhost only. Known customer IDs are required for risk scoring.

**Fairness.** Metro versus Tier-2 flag shares were 0.10726 versus 0.19880. Recall was 0.43284 versus 0.55556 and precision 0.42647 versus 0.30303. Tier-2 had just 18 positives. Treat these differences as warnings and gather more evidence before operational use.

## Monitoring and retraining
Proposed triggers for a future monitored pilot. Compare each complete week with the locked training reference. Start the indicated retraining job after two consecutive breaches. Require fresh time-based validation and human approval before promotion.

| Signal | Trigger | Response |
|---|---|---|
| Mature refund-request rate | Absolute change above 3 percentage points | Refit risk model and reassess cost |
| Median signed delay | Absolute shift above 5 minutes | Retrain risk pipeline on recent deliveries |
| Verified ticket category mix | Any class shifts above 8 percentage points | Refresh labels and retrain both routers |
| Tier recall gap | Above 5 percentage points with at least 100 positives per tier | Test reweighting and hold promotion pending review |

Rebuild policy vectors after each handbook revision and rerun the citation and refusal checks.

## Versioning
For grading this Git snapshot includes code, prompts, pinned requirements, reports, data, vectors and serialized models. In a larger system Git should track source, configuration, registry, reports and DVC pointers. DVC should version immutable raw snapshots, derived features, embeddings and weights by checksum. Identical code can fit different splits, customer clusters or coefficients when rows or their order change. Record the data checksum, encoder revision, environment and seed with each model.

## Responsible AI checklist
| Item | Assessment | Evidence or limitation |
|---|---|---|
| Data representativeness | not met | Synthetic English templates and simulated cities cannot establish real coverage |
| Missing data and outliers handled | met | docs/data_audit.md lists imputation and flags |
| Bias evaluated on all groups | not met | docs/modelling_report.md compares both required tiers only. Other groups and intersections remain untested |
| Stability under cross-validation | met | docs/modelling_report.md records means, deviations and train gaps for risk models |
| Explainability | met | docs/modelling_report.md provides forest diagnostics. These are global baseline explanations only |
| Privacy | met | Synthetic-only scope, local inference and no real customer records. See Model card for deployment limits |
| Human oversight for high-risk decisions | met | Model card requires review and docs/agent_report.md shows advisory outputs |
| Continuous monitoring | not met | Monitoring and retraining defines triggers. No live telemetry is running |

## Local checks
Run `python -m src.checks` after building the artifacts. Use the JSON examples in docs/api_log.md with GET /health, POST /predict-risk, POST /triage or POST /ask. A fresh session_id starts a new conversation. The optional interactive API reference is at /docs on the local server.

This project was built with AI assistance using the supplied synthetic generator and assessment brief. The commits record a single work session.
