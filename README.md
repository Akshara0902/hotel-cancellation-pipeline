# Hotel Booking Cancellation Pipeline

An AI-ready data engineering and visualization workflow that predicts whether a hotel booking will be cancelled.

## Problem
Hotels lose revenue when guests cancel late. This project takes raw booking data, cleans and validates it, explores it, builds ML-ready features and a reusable preprocessing pipeline, tracks model experiments, and shows the insights in an interactive dashboard.

## Dataset
Hotel Booking Demand dataset (about 119,000 bookings, 32 columns). A 500-row sample is in `data/raw/sample.csv`.

## Workflow
Raw data -> Cleaning -> Validation -> EDA -> Feature engineering -> Preprocessing pipeline -> Model training (MLflow) -> Dashboard

## Project Structure
| Folder / File | Purpose |
|---|---|
| `data/raw` | Downloaded dataset and 500-row sample |
| `data/clean` | Cleaned data, engineered features, validation report |
| `src/acquire.py` | Downloads the dataset |
| `src/clean.py` | Cleans the data |
| `src/validate.py` | Runs data quality checks |
| `src/eda.py` | Creates EDA charts |
| `src/features.py` | Creates new features |
| `src/pipeline.py` | Reusable preprocessing pipeline |
| `src/train.py` | Trains models and tracks them with MLflow |
| `src/make_notebook.py` | Builds the results notebook |
| `notebooks` | EDA and modelling notebook |
| `models` | Exported model, pipeline and comparison table |
| `dashboard/app.py` | Streamlit dashboard |
| `tests` | Automated tests (pytest) |
| `screenshots` | EDA charts and result screenshots |

## How to Run
Run these commands from the main project folder, in this order:

```
pip install -r requirements.txt
python3 src/acquire.py
python3 src/clean.py
python3 src/validate.py
python3 src/eda.py
python3 src/features.py
python3 src/pipeline.py
python3 src/train.py
python3 -m pytest tests -v
python3 -m streamlit run dashboard/app.py
```

To see the experiment tracking dashboard:
```
python3 -m mlflow ui --port 5000
```

## Results
- Overall cancellation rate: XX%
- Best model: XX (F1 = XX, accuracy = XX)
- Key insights: (write 2-3 findings from your charts)

## Tools Used
Python, pandas, scikit-learn, XGBoost, MLflow, Streamlit, matplotlib, pytest, GitHub Codespaces
