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
