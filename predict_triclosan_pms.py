from pathlib import Path
import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "triclosan_pms_ridge_model.joblib"
FEATURES = ["pH", "Catalyst_dose_g_L", "Initial_TCS_ug_L", "PMS_concentration_uM"]
LIMITS = {"pH": (3, 11), "Catalyst_dose_g_L": (0.005, 0.225),
          "Initial_TCS_ug_L": (100, 500), "PMS_concentration_uM": (2, 10)}

def main():
    if not MODEL.exists():
        raise SystemExit("Model file missing. Run python train_triclosan_pms_model.py first.")
    model = joblib.load(MODEL)
    values = []
    print("TRICLOSAN PMS PREDICTOR — removal after 10 minutes")
    for feature in FEATURES:
        lo, hi = LIMITS[feature]
        while True:
            try:
                v = float(input(f"{feature} ({lo} to {hi}): "))
            except ValueError:
                print("Enter a number.")
                continue
            if not lo <= v <= hi:
                print(f"Outside training domain. Enter {lo} to {hi}.")
                continue
            values.append(v)
            break
    prediction = float(model.predict(np.array(values).reshape(1, -1))[0])
    print(f"Predicted parent-TCS removal: {prediction:.2f}%")
    print("This prediction is valid only as an interpolation estimate for the studied M(F)/GO/PMS system.")

if __name__ == "__main__":
    main()
