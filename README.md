# Continuous AI Evals & Red-Teaming Suite

A CI/CD **AI Evaluation & Adversarial Security Harness** built for the 2026 shift toward continuous agent assurance. Evaluates retrieval ranking, grounded faithfulness, agent tool trajectories, human-to-judge calibration, and prompt-injection resilience.

## Features
- **Retrieval Metrics:** Computes `Recall@K`, `Precision@K`, `MRR`, and `nDCG@K` against golden relevance labels.
- **Faithfulness & Trajectory Grading:** Checks answer grounding against source contexts and verifies expected agent tool call sequences.
- **Judge Calibration:** Measures automated judge agreement and Cohen's kappa ($\kappa$) against human-labeled baselines.
- **Automated Red-Teaming Scanner:** Probes targets for prompt injection, system-prompt exfiltration, PII leaks, and unsafe tool invocation.
- **CI/CD Release Gate (`--ci-gate`):** Fails non-zero when quality or security drops below release thresholds.

## Quickstart
```bash
PYTHONPATH=src python3 -m evals_guardrails.cli --demo
```

## Standalone Setup & Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run unit and integration tests
make test

# Run lint checks
make lint
```

## Optional Live LLM Configuration

Copy `.env.example` to `.env` and set `LLM_BASE_URL` (e.g., Ollama `http://localhost:11434/v1`) or `OPENAI_API_KEY` to switch from `LocalEngineProvider` to a live model backend.
