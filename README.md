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
- Total bookings analysed: 87,229
- Overall cancellation rate: 27.5%
- Best model: XGBoost (F1 = 0.686, accuracy = 0.839, ROC-AUC = 0.903)
- Key insights:
  - City Hotel has the higher cancellation rate (30.1%) compared with Resort Hotel (23.5%).
  - Cancellations are highest for August arrivals (32.2%) and lowest for November (21.2%).
  - Bookings made 30 days or less ahead cancel 16.4% of the time, versus 39.7% for bookings made more than 180 days ahead.
  - Deposit type 'Non Refund' has the highest cancellation rate (94.7%).

### Model comparison

| model | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|
| LogisticRegression | 0.7993 | 0.6921 | 0.4877 | 0.5722 | 0.8464 |
| RandomForest | 0.8352 | 0.7662 | 0.5775 | 0.6586 | 0.8998 |
| XGBoost | 0.8385 | 0.7385 | 0.6397 | 0.6856 | 0.9026 |

## Tools Used
Python, pandas, scikit-learn, XGBoost, MLflow, Streamlit, matplotlib, pytest, GitHub Codespaces
