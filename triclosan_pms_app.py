from pathlib import Path

import joblib
import numpy as np
import streamlit as st


# -----------------------------------------------------------------------------
# Model file
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "triclosan_pms_ridge_model.joblib"

st.set_page_config(
    page_title="Triclosan removal estimation",
    page_icon=None,
    layout="centered",
)


@st.cache_resource
def load_model(model_path: str):
    """Load the trained model once per Streamlit session."""
    return joblib.load(model_path)


st.title("Triclosan removal estimation")
st.caption("Computational research prototype | MIL-101(Fe)/GO + PMS treatment")
st.write(
    "Estimate parent-triclosan removal for a 10-minute treatment using the "
    "experimental conditions represented in the source study."
)
st.divider()


# -----------------------------------------------------------------------------
# Load model and show a useful error if the file is missing
# -----------------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error(
        "The trained model file was not found. Place "
        "'triclosan_pms_ridge_model.joblib' in the same folder as this app."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"The trained model could not be loaded: {exc}")
    st.stop()


# -----------------------------------------------------------------------------
# Experimental conditions
# -----------------------------------------------------------------------------
st.subheader("Experimental conditions")
st.caption("Enter values within the ranges used to develop the model.")

with st.form("triclosan_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        ph = st.number_input(
            "Initial pH",
            min_value=3.0,
            max_value=11.0,
            value=7.0,
            step=0.1,
            format="%.1f",
            help="Allowed range in the source dataset: pH 3 to 11.",
        )
        catalyst_dose = st.number_input(
            "Catalyst dose (g/L)",
            min_value=0.005,
            max_value=0.225,
            value=0.115,
            step=0.005,
            format="%.3f",
            help="MIL-101(Fe)/graphene oxide catalyst dose. Range: 0.005 to 0.225 g/L.",
        )

    with col2:
        initial_tcs = st.number_input(
            "Initial TCS concentration (µg/L)",
            min_value=100.0,
            max_value=500.0,
            value=300.0,
            step=10.0,
            format="%.0f",
            help="Initial triclosan concentration. Range: 100 to 500 µg/L.",
        )
        pms_concentration = st.number_input(
            "PMS concentration (µM)",
            min_value=2.0,
            max_value=10.0,
            value=6.0,
            step=0.5,
            format="%.1f",
            help="Peroxymonosulfate concentration. Range: 2 to 10 µM.",
        )

    calculate = st.form_submit_button("Calculate removal")


# -----------------------------------------------------------------------------
# Calculate only after the user submits the form
# -----------------------------------------------------------------------------
if calculate:
    input_values = np.array(
        [[ph, catalyst_dose, initial_tcs, pms_concentration]],
        dtype=float,
    )
    try:
        predicted_removal = float(model.predict(input_values)[0])
        st.session_state["triclosan_last_result"] = {
            "pH": float(ph),
            "catalyst_dose": float(catalyst_dose),
            "initial_tcs": float(initial_tcs),
            "pms_concentration": float(pms_concentration),
            "predicted_removal": predicted_removal,
        }
    except Exception as exc:
        st.error(f"Prediction could not be calculated: {exc}")


# -----------------------------------------------------------------------------
# Display the latest result as a simple research readout
# -----------------------------------------------------------------------------
result = st.session_state.get("triclosan_last_result")

st.divider()
st.subheader("Prediction result")

if result is None:
    st.caption("No estimate has been calculated yet. Enter the conditions above and select Calculate removal.")
else:
    removal = result["predicted_removal"]

    if 0.0 <= removal <= 100.0:
        remaining = result["initial_tcs"] * (1.0 - removal / 100.0)
        st.write(f"**Predicted parent-TCS removal:** {removal:.2f}%")
        st.write(f"**Estimated TCS remaining:** {remaining:.2f} µg/L")
        st.caption(
            "The remaining concentration is calculated from the predicted removal "
            "percentage; it is not a separate model output or a laboratory measurement."
        )
    else:
        st.warning(
            f"The model returned {removal:.2f}%, which is outside the physical "
            "0–100% range. Treat this input combination as an unreliable prediction."
        )

    st.write("**Conditions used for this estimate**")
    st.table(
        [
            {"Parameter": "Initial pH", "Value": f"{result['pH']:.1f}"},
            {"Parameter": "Catalyst dose", "Value": f"{result['catalyst_dose']:.3f} g/L"},
            {"Parameter": "Initial TCS", "Value": f"{result['initial_tcs']:.0f} µg/L"},
            {"Parameter": "PMS concentration", "Value": f"{result['pms_concentration']:.1f} µM"},
            {"Parameter": "Contact time", "Value": "10 minutes (fixed)"},
        ]
    )


# -----------------------------------------------------------------------------
# Model information
# -----------------------------------------------------------------------------
st.divider()
st.subheader("About this model")
st.write("**Algorithm:** Quadratic Polynomial Ridge Regression")
st.write("**Dataset:** 30 measured experimental runs (Ebrahimi et al., 2025, Supplementary Table S4)")
st.write("**Prediction:** Parent-triclosan removal after 10 minutes")
st.write(
    "**Validation:** Nested leave-one-out cross-validation | "
    "MAE: 1.766 percentage points | RMSE: 2.190 percentage points | R²: 0.848"
)

st.caption(
    "Scope: evaluated within one study only; not externally validated. "
    "Use within the displayed input ranges and for the studied M(F)/GO–PMS treatment. "
    "This model does not predict mineralisation or toxicity."
)
st.caption(
    "Source: Ebrahimi et al. (2025), Environmental Technology & Innovation. "
    "Actual experimental responses from Supplementary Table S4. "
    "[DOI: 10.1016/j.eti.2025.104360](https://doi.org/10.1016/j.eti.2025.104360)"
)
