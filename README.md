<<<<<<< HEAD
# Hyperlocal Flood Prediction

A complete, conventional machine-learning project using **Logistic Regression, K-Nearest Neighbors (KNN), and Decision Tree only**. It treats the four tags in `risk_labels` as a multi-label classification target. No XGBoost or Random Forest is included.

## Project structure

- `notebooks/01_Data_Preprocessing_Original.ipynb` — the supplied preprocessing notebook.
- `src/data.py` — duplicate removal and extraction of four binary risk labels.
- `src/pipeline.py` — leakage-safe preprocessing and the three requested estimators.
- `src/train.py` — train/test split, training, comparison, reports and model serialization.
- `app.py` — Streamlit prediction interface with coordinate map.
- `data/raw/` — put the original CSV here.
- `models/` and `reports/` — generated after training.

## 1. Environment setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py` is not recognized, install Python 3.10+ from python.org and enable **Add Python to PATH**, then reopen PowerShell.

## 2. Add the dataset

Copy `urban_pluvial_flood_risk_dataset.csv` into `data/raw/`. The project expects the column names used by the supplied notebook:

`risk_labels`, `latitude`, `longitude`, `elevation_m`, `drainage_density_km_per_km2`, `storm_drain_proximity_m`, `historical_rainfall_intensity_mm_hr`, `return_period_years`, `city_name`, `admin_ward`, `catchment_id`, `dem_source`, `land_use`, `soil_group`, `storm_drain_type`, `rainfall_source`.

`risk_labels` should contain pipe-separated tags: `low_lying|extreme_rain_history|ponding_hotspot|sparse_drainage` (only the applicable tags for each row). If your file uses different names, update `config.py` and `src/data.py` accordingly.

## 3. Train and evaluate

From the project root:

```powershell
python -m src.train
```

The script creates three model files, `models/best_model.pkl`, `models/metadata.json`, `reports/model_comparison.csv`, `reports/best_model_classification_report.json`, and test predictions. The best model is selected by macro-F1 on the held-out test set. Review class support and per-label metrics; a high score is not guaranteed.

## 4. Run the application

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal. The application requires a successfully trained `models/best_model.pkl`.

## Important limitations

- The uploaded notebook was provided, but the actual CSV dataset was not included. Therefore this ZIP contains a runnable training workflow, not pre-trained models or verified performance scores. Add the actual dataset and run training first.
- This is multi-label classification, not a calibrated probability model. The app reports four independent predicted indicators and does not claim a validated flood probability.
- The map currently marks the entered coordinate; it is not a flood extent map or live GIS hazard layer.
- Use a spatially separated validation/test strategy for final research evaluation if rows from nearby locations are correlated. Random splitting can overstate generalization to unseen neighborhoods.
- This project is an academic prototype, not an operational emergency-warning service.
=======
# Hyperlocal_Flood_Prediction
>>>>>>> 2c05a3ebaf7e304f1c44462f17a48890535ba9bc
