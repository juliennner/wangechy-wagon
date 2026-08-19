# Wangechy Mission Decision Intelligence

An explainable, uncertainty-aware decision-support system for aircraft mission selection, balancing mission fit, economics, and operational trade-offs.

## Why this project exists

This project explores a practical decision-intelligence problem: given a mission profile, what aircraft is best suited for the job when the decision depends on range, passenger capacity, fuel efficiency, operating cost, and confidence in the underlying data?

Rather than treating aircraft choice as a simple spreadsheet exercise, the project combines:

- engineering-style mission scoring
- synthetic mission generation
- machine learning prediction
- Monte Carlo uncertainty analysis
- SHAP-style explanations
- break-even / sensitivity analysis
- interactive decision support in Streamlit

The result is a portfolio-ready prototype that demonstrates AI engineering fundamentals in a domain-specific setting: aviation decision support.

## What the application does

The app accepts a mission profile such as:

- annual flight hours
- trip distance
- passenger requirement
- operating assumptions like fuel price and fixed costs

It then evaluates a fleet of aircraft and produces:

- mission-fit scoring
- cost and range comparisons
- Pareto-style trade-off visualization
- ML ranking against the engineering model
- Monte Carlo robustness checks
- feature-level explanations for the recommended aircraft

## Project identity

This project is best framed as:

AI decision intelligence for aviation mission selection

It is not just an aircraft recommendation app. It is a layered decision-support system spanning:

- engineered simulation
- data generation
- feature engineering
- ML ranking
- uncertainty reasoning
- explainability
- operational trade-off analysis

## Architecture

The system follows a clear pipeline:

1. Load and validate aircraft master data
2. Score each aircraft against the requested mission using engineering rules
3. Compute cost, range, and utilization metrics
4. Generate a synthetic V7 mission dataset for model training
5. Train a RandomForest classifier to approximate which aircraft are most suitable
6. Produce ML and engineering rankings for the current mission
7. Run uncertainty simulation and evaluate recommendation robustness
8. Show local explanations and decision-support visuals

## AI / ML methods

This project demonstrates a practical, transparent AI workflow:

- synthetic data generation from an engineering simulator
- rule-based feature engineering and mission scoring
- supervised classification for winner prediction
- grouped validation and evaluation diagnostics
- feature importance analysis
- local explanation via SHAP when available
- graceful heuristic fallback when SHAP is unavailable
- Monte Carlo robustness and scenario stress testing

## Engineering / domain logic

The core domain logic is intentionally simple but meaningful:

- range suitability relative to mission distance
- capacity suitability relative to passenger requirement
- utilization contribution based on annual flight hours
- cost normalization for operational efficiency
- range margin analysis

These scores are then combined into a composite mission fit value used for ranking.

## Uncertainty and explainability

The app intentionally separates engineering truth from ML approximation:

- the engineering model remains the baseline
- the ML model acts as a surrogate and ranking aid
- Monte Carlo analysis measures robustness under uncertainty
- explanation panels show which features contribute most to the recommendation

This is a more credible AI engineering story than a bare ML recommender because the model is grounded in an explicit operational simulation rather than a black-box ranking layer.

## Sustainability lens

The project is positioned around operational efficiency and trade-off analysis. It is not yet a full sustainability accounting platform, but it contains the right foundations for a sustainability-aware decision story by tracking:

- fuel burn
- annual operating cost
- mission efficiency
- range versus payload trade-offs
- utilization and cost-opportunity balance

A future version could extend this with explicit emissions accounting, CO2-per-passenger-km, and mission-level sustainability metrics.

## Repository structure

- `app.py` — Streamlit application entry point and UI orchestration
- `src/` — simulation, data, ML, explainability, and scoring modules
- `data/aircraft.csv` — aircraft master dataset
- `tests/` — contract and Monte Carlo smoke tests
- `models/` — local model output directory (generated artifacts, not intended for public publication)
- `logs/` — local runtime logs (generated artifacts)

## Quick start

1. Create a virtual environment

   python -m venv .venv
   .\.venv\Scripts\activate

2. Install dependencies

   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt

3. Run the app

   streamlit run app.py

4. Optional smoke checks

   python run_smoke_test.py
   python -m pytest -q

## Reproducibility notes

This project is designed to be reproducible locally, but it is still best treated as a research and portfolio prototype rather than a production-grade regulated aviation model.

Key reproducibility elements:

- explicit dependency file
- deterministic seed support in Monte Carlo and mission generation
- versioned local training outputs
- data contracts for ML and engineering schemas

For more details, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Current maturity

This repository is a strong technical prototype and a credible AI engineering portfolio project, but it is still a prototype-level system rather than a full production decision platform.

Important limitations:

- the aircraft data is synthetic / curated and not a real-world fleet operational database
- model performance is dependent on simulator-generated labels
- sustainability metrics are operationally relevant but not yet a full lifecycle analysis
- the repository still requires a clean public-facing narrative and stricter artifact hygiene before GitHub publication

## Future directions

High-value future work includes:

- stronger emissions and sustainability modeling
- richer mission profile generation
- model calibration and evaluation reporting
- explicit model metadata and version registry
- deeper scenario analyses and counterfactual reasoning
- stronger public documentation and architecture handoff

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).
