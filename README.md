# Triclosan PMS Machine-Learning Predictor

## Final project scope
Predict **parent-Triclosan removal efficiency (%) after 10 minutes** for the
MIL-101(Fe)/graphene oxide activated peroxymonosulfate system (M(F)/GO/PMS)
reported by Ebrahimi et al. (2025).

The model does not predict photocatalysis, biodegradation, TOC mineralisation,
transformation-product concentrations, or toxicity.

## Dataset
30 central-composite experimental runs from Supplementary Table S4.
Inputs: pH, M(F)/GO catalyst dose (g/L), initial TCS concentration (µg/L), PMS concentration (µM).
Target: the source's **actual experimental TCS removal (%)** column.
The paper's CCD/ANFIS predicted columns are not used as targets.

Source: Ebrahimi et al. (2025), *Environmental Technology & Innovation* 40, 104360.
DOI: https://doi.org/10.1016/j.eti.2025.104360

## Model and validation
Degree-2 polynomial feature expansion + standardized Ridge regression.
Validation uses nested leave-one-out cross-validation: every outer test point is
excluded from the inner 4-fold hyperparameter selection.

- N = 30
- MAE = 1.766 percentage points
- RMSE = 2.190 percentage points
- R² = 0.848

These metrics describe internal interpolation within one study's experimental design.
They do not demonstrate generalisation to other studies or treatment technologies.

## Run in VS Code (Windows)
```powershell
python -m pip install -r requirements.txt
python train_triclosan_pms_model.py
python predict_triclosan_pms.py
```

Optional interactive demo:
```powershell
streamlit run triclosan_pms_app.py
```

## Training ranges — do not extrapolate
- pH: 3–11
- Catalyst dose: 0.005–0.225 g/L
- Initial TCS: 100–500 µg/L
- PMS: 2–10 µM

## Files
- `triclosan_pms_experimental_data.csv`: 30 actual source experimental responses.
- `train_triclosan_pms_model.py`: reproducible training and nested validation.
- `triclosan_pms_ridge_model.joblib`: fitted model.
- `predict_triclosan_pms.py`: terminal prediction utility.
- `triclosan_pms_app.py`: optional Streamlit interface.
- `nested_LOOCV_predictions.csv`: held-out predictions for all 30 runs.
- `model_metrics.csv` and `.json`: performance report.
- PNG plots: actual-vs-predicted and residual diagnostics.
