# Public Bus Passenger Demand MLOps

## Problem statement

Estimate passenger demand on public bus routes for routine and festival travel. This project packages feature engineering, model selection, MLflow registration, a Prefect workflow and a FastAPI prediction service.

## Objectives

- Preserve the supplied CSV records and use the separate V1/V2 training files.
- Select the production estimator using validation MAE within each training dataset.
- Evaluate both final estimators on the same held-out data without using it for fitting or selection.
- Serve routine and festival predictions through a validated API.

## Software requirements

Python 3.11 and the packages listed in `requirements.txt` are required. Install them manually with `python -m pip install -r requirements.txt` from this directory.

## Project structure

```text
Public-Bus-Demand-MLOps/
├── api/app.py
├── data/                         # byte-for-byte copies; originals remain in the workspace data folder
├── features/                     # generated engineered feature CSVs
├── models/                       # generated model and comparison artifacts
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── pipeline.py
├── tests/test_api.py
├── .github/workflows/ci.yml
├── .gitignore
├── README.md
└── requirements.txt
```

The six supplied CSV/manifest files are included under this project's `data/` directory so a clean GitHub Actions checkout is self-contained. They were copied byte-for-byte from the workspace's `../data/` directory; the originals were not modified. The code prefers project-local files and falls back to the workspace data directory when needed.

## Dataset versions

- V1 training: `data/v1_training_records.csv` (280 training rows; routine service).
- V2 training: `data/v2_training_records.csv` (380 training rows; routine plus festival service).
- Common evaluation: `data/heldout_evaluation.csv` (40 rows, 20 routine and 20 festival).
- `bus_demand_v1.csv`, `bus_demand_v2.csv`, and the supplied manifest are preserved as generated inputs; training uses only the specified training record files.

The common held-out set is only evaluated after each model is refit on its complete training set. It is not used for preprocessing fit, validation, hyperparameter tuning or production selection.

Integrity checks in preprocessing verify the V1/V2 minimum counts, festival coverage, unique IDs within each split, and held-out ID isolation before training begins. The supplied files currently have no missing values; the fitted preprocessing pipeline was separately verified with injected missing numeric and route values.

## Feature engineering and preprocessing

`src/preprocessing.py` loads the existing training and held-out CSVs and derives:

- `route_demand_index = historical_demand / route_distance` (zero distances produce a missing value for imputation).
- `peak_activity_score = is_peak_hour * local_activity`.
- `is_weekend` from `day_of_week` values 5 and 6.

The passenger target and record ID are excluded from predictors. The reusable feature function is also used for API requests. During model fitting, a scikit-learn `ColumnTransformer` applies median imputation and standard scaling to numerical predictors and most-frequent imputation plus one-hot encoding to the route. The fitted preprocessing and estimator are stored together in one pipeline.

The workflow writes `features/train_features_v1.csv`, `features/train_features_v2.csv`, and `features/test_features.csv` when run.

## Model training and MLflow

V1 uses `DecisionTreeRegressor`; V2 uses `RandomForestRegressor`. Each gets its own 80/20 validation split from its training records. The lower validation MAE identifies the production model. Both models are then refit on all of their respective training rows and evaluated against the same held-out set. `models/model_comparison.csv` contains overall MAE, RMSE and R² plus routine and festival MAE. The selected pipeline is saved as `models/best_model.pkl`, with its selected name and MLflow version in `models/production_model.json`. `models/mlflow_registry_evidence.json` records both registrations from the latest run.

Both fitted models are logged and registered in the MLflow registry as `BusPassengerDemand`. Parameters include algorithm and dataset version; metrics include validation MAE and the held-out measurements. MLflow uses its default local tracking store unless configured externally.

### Verified run results

Measured on the supplied common 40-row held-out set:

| Model | Validation MAE | Held-out MAE | RMSE | R² | Routine MAE | Festival MAE |
|---|---:|---:|---:|---:|---:|---:|
| V1 Decision Tree | 11.517857 | 26.650000 | 33.805325 | -0.148127 | 9.400000 | 43.900000 |
| V2 Random Forest | 8.163224 | 10.105125 | 12.928884 | 0.832065 | 6.405750 | 13.804500 |

V2 was selected using its lower validation MAE and saved as the production model. The latest complete Prefect run registered both models; their exact registry versions and run IDs are stored in `models/mlflow_registry_evidence.json`. Previous MLflow versions are retained in the local registry. The flow completed all five tasks and pytest passed 12 tests. GitHub Actions run 2 passed on commit `260ac208ae11a1efaf4c8395aa89f11cc0fdad47`: https://github.com/Saketh-CSE/Public-Bus-Demand-MLOps/actions/runs/47481363550. Run 1 exposed the bare-`pytest` import-path issue, fixed by invoking `python -m pytest -v`.

## Prefect workflow

From this project directory, manually execute:

```bash
python -m src.pipeline
```

The flow reads existing CSVs, stores engineered feature files, selects and refits both models, evaluates the common held-out set, logs/registers models, and writes the model artifacts. It does not regenerate datasets.

## GitHub Actions

`.github/workflows/ci.yml` runs on pushes and pull requests to `main`. It installs the requirements, runs the Prefect pipeline against the included existing data, then runs pytest. It does not deploy the API.

## FastAPI

Run the workflow first to create the selected model, then start the service from the project directory:

```bash
uvicorn api.app:app --reload
```

Health check: `GET http://127.0.0.1:8000/health`.

Routine request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"route":"Vijayawada-Mangalagiri","departure_hour":17,"day_of_week":5,"route_distance":15,"historical_demand":101,"is_peak_hour":1,"is_festival":0,"local_activity":8}'
```

Festival request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"route":"Vijayawada-Mangalagiri","departure_hour":17,"day_of_week":5,"route_distance":15,"historical_demand":101,"is_peak_hour":1,"is_festival":1,"local_activity":8}'
```

The response includes `predicted_passengers` and `travel_condition`. Invalid inputs return HTTP 422.

## Tests

After training has produced `models/best_model.pkl`, run:

```bash
pytest -q
```

The API tests cover health, routine and festival predictions, negative demand, invalid departure hour and nonpositive route distance.

Regenerate the report from the measured artifacts with `python scripts/generate_report.py`.
