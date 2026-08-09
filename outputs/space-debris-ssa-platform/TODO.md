# TODO — Genuine ML Layer for SSA Platform

## Objective
Add a genuine, scientifically defensible machine-learning layer (HistGradientBoostingClassifier) to the existing
physics-based SSA platform. The ML layer performs conjunction-risk classification/prioritization on top of the
existing SGP4 + Foster 2D Pc physics engine. It does NOT replace physics.

## Status Legend
- [ ] Not started
- [x] Done/completed

## Phase 0 — Pre-training analysis (REQUIRED before training)
- [x] Audit existing repo (risk.py, conjunction.py, orbit.py, tle_provider.py, main.py, models.py, requirements, frontend)
- [x] Confirm NO genuine ML exists (risk.py weights are heuristic, not trained)
- [x] Verify ESA Collision Avoidance dataset availability + download
- [x] Inspect ESA dataset structure (162,634 rows, 13,154 events, 103 cols, `risk` = log10 Pc)
- [ ] Compute target class distribution (Pc = 10^risk, map to classes)
- [ ] Check class imbalance; decide handling without touching test set
- [ ] Verify all 8 proposed features are computable in production; document units/frames
- [ ] Identify/remove leakage-prone columns
- [ ] Confirm event-grouped split (no event_id overlap)

## Phase 1 — ML pipeline (backend/ml/)
- [ ] Create FEATURE_SCHEMA.py (shared schema, FEATURE_SCHEMA list)
- [ ] Create prepare_dataset.py (download/validate/extract/group-split)
- [ ] Create train_model.py (train HGB, save joblib + metadata)
- [ ] Create evaluate_model.py (metrics, confusion matrix, high/critical recall, save model_metrics.json)
- [ ] datasets/README.md (provenance, licensing)
- [ ] .gitignore entries for large CSV + model artifact

## Phase 2 — Backend integration (backend/app/)
- [ ] requirements.txt add scikit-learn, joblib
- [ ] services/ai/__init__.py
- [ ] services/ai/feature_engineering.py (production feature computation)
- [ ] services/ai/model_service.py (lazy load, inference, degraded-state)
- [ ] services/ai/explainability.py (feature importance / top contributors)
- [ ] conjunction.py: add ML inference per event (ml_risk_class, ml_confidence, class_probabilities, ml_top_features, ml_explanation)
- [ ] conjunction.py: Smart Filter uses ML output
- [ ] Risk.py: keep physics intact; add ML status plumbing only
- [ ] main.py: model status endpoint + expose ML fields

## Phase 3 — Frontend (src/)
- [ ] ssaClient.js passthrough new ML fields
- [ ] App.jsx: Smart AI Filter — show model name, ML risk, confidence, physics risk, top ML features, model version
- [ ] App.jsx: Collision Analysis — Physics Assessment vs ML Assessment panels
- [ ] Handle degraded (model unavailable) state clearly

## Phase 4 — Testing
- [ ] backend/tests/test_ml.py (feature extraction, preprocessing, model loading, prediction, invalid input, metadata, explainability)
- [ ] Integration tests (conjunction -> features -> inference -> FastAPI response)
- [ ] Regression: SGP4, Foster Pc, conjunction, reports continue to work
- [ ] Run backend import test, backend tests, ML training/eval test, API smoke tests

## Phase 5 — Documentation
- [ ] README.md AI/ML methodology section
- [ ] IMPLEMENTATION_PROGRESS.md detailed record
- [ ] Final report (files created/modified, deps, model, dataset, samples, metrics, limitations)

## Phase 6 — Verification
- [ ] frontend build
- [ ] backend import test
- [ ] backend tests
- [ ] ML training/evaluation test
- [ ] API smoke tests
