# Model registry

| File         | Data                            | Model     | Parameters                                                                       |      AUC |   F1 at 0.5 | Date       |
|:-------------|:--------------------------------|:----------|:---------------------------------------------------------------------------------|---------:|------------:|:-----------|
| model_v1.pkl | data/processed/orders_model.csv | Logistic  | StandardScaler, liblinear L2 C=1 seed 42                                         | 0.791082 |    0.342857 | 2026-12-17 |
| model_v2.pkl | data/processed/orders_model.csv | RandomXGB | n_estimators=60, max_depth=2, learning_rate=0.08, subsample=1.0, random_state=42 | 0.793731 |    0.330097 | 2026-12-17 |

Versions can coincide when tuning fails to beat the best baseline. Decision threshold is applied at serving time.
