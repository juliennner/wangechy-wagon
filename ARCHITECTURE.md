# Architecture Overview

## 1. System purpose

The application is a decision-support system for aircraft selection under a mission profile. It combines a deterministic engineering score with a learned surrogate model to help users compare how an aircraft performs under a mission, while also exposing uncertainty and explainability.

## 2. High-level architecture

The system is built around four layers:

### Data layer
- `data/aircraft.csv` contains the aircraft master dataset
- validation and schema checks live in `src/data_pipeline.py` and `src/contracts.py`
- the data model is deliberately lightweight and domain-specific

### Engineering simulation layer
- `src/mission_analysis.py` computes mission suitability
- `src/economics.py` computes operating cost metrics
- `src/scoring.py` combines component scores into a mission-fit score
- this layer acts as the canonical source of truth for the project

### ML / inference layer
- `src/mission_dataset_v7.py` generates the training dataset
- `src/ml_engine.py` prepares features and trains a RandomForest model
- `src/schema.py` enriches engineering results for ML inference
- `predict_current_mission` produces the current mission ranking

### Decision intelligence layer
- `src/mc_engine.py` runs Monte Carlo mission simulations
- `src/explainability.py` computes SHAP or fallback explanation data
- `src/sensitivity.py` evaluates threshold behavior and break-even conditions
- `app.py` integrates all outputs into the UI

## 3. Core flow

1. User selects a mission profile and operating assumptions in the Streamlit app.
2. Aircraft data is loaded and validated.
3. Each aircraft is evaluated against the mission using engineering rules.
4. Cost, range, capacity, and utilization metrics are computed.
5. A V7-style synthetic mission dataset is generated from the same scoring logic.
6. The ML model is trained on the synthetic labels.
7. The current mission is scored by the engineering model and by the ML model.
8. Monte Carlo simulation estimates robustness under variability.
9. Explainability and sensitivity outputs surface why a recommendation was made.

## 4. Data contracts

The project now contains explicit schema validation patterns for:

- aircraft master data
- V7 training data
- inference data

This is a deliberate improvement over a loose dataframe pipeline. The contract layer helps detect silent schema drift and prevents broken training / inference alignment.

## 5. Training pipeline design

The synthetic dataset is intended to answer the question:

For many simulated mission scenarios, which aircraft is the strongest fit given engineering scoring rules?

This training dataset is then used to train a model that approximates the relationship between observable mission and aircraft attributes and the winner label.

Important design principle:

The engineering model remains the ground truth. The ML model is a surrogate and a decision-aid layer, not a final authority.

## 6. Why the app is structured this way

This approach demonstrates a more credible AI engineering pattern than a plain recommender:

- engineering logic defines the domain
- synthetic data captures mission variability
- ML learns from that data
- uncertainty checks guard against overconfidence
- explainability makes the decision interpretable

## 7. Known limitations

- The synthetic dataset does not replace real-world operational data.
- The ML model is learning patterns from a simulator, not from a validated airline dataset.
- Sustainability metrics are not yet a full lifecycle model.
- The project is portfolio-oriented and should be framed as a prototype rather than a production aviation decision system.

## 8. Recommended direction

The strongest future move is to keep the engineering simulator as the anchor and widen the AI layer with:

- stronger calibration reporting
- robust model metadata
- stronger sustainability metrics
- richer mission scenarios
- counterfactual and sensitivity analysis
