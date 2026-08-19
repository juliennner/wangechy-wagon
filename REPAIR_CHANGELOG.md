REPAIR CHANGELOG
=================

Summary: Repairs to ensure ML inference uses enriched engineering results, guard edge cases, reduce default training size for interactive runs, and add ML feature validation before prediction.

Entries:

1) Problem: ML inference received engineering results without the mission-level columns required by the ML feature contract (V7/V8 mismatch). This could crash prepare_ml_features or silently swap mission requirement and aircraft capacity.
   - Root cause: app.py passed results_df directly to predict_current_mission without calling enrich_engineering_results_for_ml.
   - Files changed: app.py
   - Solution: Enrich engineering results with mission-level columns prior to ML inference using enrich_engineering_results_for_ml. Build a capacity lookup from the master aircraft dataframe where available. Validate ML feature preparation using prepare_ml_features and stop with a clear error message if validation fails.
   - Verification: run_smoke_test.py executed V7 generation, trained model and produced valid ML ranking preview.

2) Problem: Unhandled None for decision_margin in UI caused TypeError in JULIE VERDICT when only a single aircraft exists.
   - Root cause: decision_margin could be None and later used in numeric comparisons and formatted calls.
   - Files changed: app.py
   - Solution: Guard logic to handle decision_margin is None; display "N/A" and provide an appropriate verdict message.
   - Verification: Code path tested indirectly by smoke test and code inspection.

3) Problem: Default V7 mission count (50,000) and RF complexity were heavy for interactive/dev runs.
   - Root cause: prior defaults were tuned for full experiments and may time out on smaller deployments.
   - Files changed: app.py
   - Solution: Reduced default v7_mission_count to 5,000 in app.py (further reduced to 200 in smoke test for speed) and added a comment explaining the change. The architecture remains unchanged; the default can be adjusted via the variable.
   - Verification: smoke test used n_missions=200 for quick validation; training succeeded.

4) Enhancement: Add ML model persistence (save/load) to avoid retraining on every run.
   - Root cause: training was performed on each run with no persistence.
   - Files changed: src/ml_engine.py, app.py, run_smoke_test.py
   - Solution: Implemented save_training_result and load_training_result using joblib; added 'models' directory usage in app.py and a 'Save trained model' option in the UI.
   - Verification: run_smoke_test.py saves and reloads a model, and loaded model metrics match the original.

5) Enhancement: Add ML training controls and a dedicated Train button in the Streamlit UI to avoid automatic retraining.
   - Files changed: app.py
   - Solution: Added sidebar controls for training missions, RandomForest hyperparameters, load persisted toggle, Train button and save-on-completion option. Training only occurs when the user presses Train, or when a persisted model is loaded.
   - Verification: UI code paths exercised in run_smoke_test and code inspection.

6) Enhancement: Add diagnostic logging of feature alias resolution and model training/persistence operations.
   - Files changed: src/ml_engine.py (logging to logs/ml_engine.log)
   - Solution: resolve_feature_aliases logs the mapping; save/load functions log persistence operations.
   - Verification: logs directory created during tests and joblib persisted model operations recorded.

7) Enhancement: Add unit-check script that verifies feature alias resolution and enrichment behavior.
   - Files added: run_unit_checks.py
   - Verification: run_unit_checks.py executed and passed locally.

Files modified or created:
- Modified: app.py (ML controls, guarded ML flow, enrichment before inference, decision_margin guard)
- Modified: src/ml_engine.py (feature alias resolver, model persistence, logging, model params)
- Created: run_smoke_test.py (smoke test exercising train, persist, reload, inference)
- Created: run_unit_checks.py (lightweight unit checks)
- Created: REPAIR_CHANGELOG.md (this file updated)

Notes:
- The fundamental architecture (V7 generator -> V8 training -> inference on enriched engineering results) was preserved.
- Additional recommended improvements (configurable training size in UI, training persistence, unit tests for alias resolution) implemented.
- Further improvements can include UI controls to persist models per-parameter set, background training, and more extensive unit tests.

V25 work started: foundational modules added for data contracts, Monte Carlo uncertainty engine, and explainability helpers. Initial pytest for contracts and Monte Carlo tests added. These provide the infrastructure needed to implement mission success probability, win-frequency, SHAP explanations, calibration diagnostics, and richer model health reporting.

Files added in V25 initial implementation:
- src/contracts.py (data contracts and validators)
- src/mc_engine.py (Monte Carlo uncertainty engine)
- src/explainability.py (SHAP helpers with graceful degradation)
- tests/test_contracts.py
- tests/test_mc.py

Next steps: wire these modules into the UI (explainability panels, Monte Carlo controls), expand ML diagnostics, add ranking evaluation and counterfactual/sensitivity engines, and begin UI reorganization into the mission-first narrative.
