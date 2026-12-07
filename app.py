
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="SepsisGuard",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 SepsisGuard")
st.subheader("Personalized Disease Risk Prediction Using Temporal Deep Learning")
st.caption(
    "Research prototype | Six-hour clinical observations | "
    "Prediction horizon: next six hours"
)

# --------------------------------------------------
# FILE LOCATIONS
# --------------------------------------------------
MODEL_PATHS = [
    "/content/SepsisGuard_Restored/SepsisGuard_GRU.keras",
    "SepsisGuard_GRU.keras"
]

PREP_PATHS = [
    "/content/SepsisGuard_Restored/SepsisGuard_preprocessing.joblib",
    "SepsisGuard_preprocessing.joblib"
]

POSITIVE_PATHS = [
    "/content/SepsisGuard_Positive_Demo.csv",
    "SepsisGuard_Positive_Demo.csv"
]

NEGATIVE_PATHS = [
    "/content/SepsisGuard_Negative_Demo.csv",
    "SepsisGuard_Negative_Demo.csv"
]

def find_file(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None

model_path = find_file(MODEL_PATHS)
prep_path = find_file(PREP_PATHS)
positive_path = find_file(POSITIVE_PATHS)
negative_path = find_file(NEGATIVE_PATHS)

if not model_path or not prep_path:
    st.error(
        "Model files are missing. Please restore the model and "
        "preprocessing files before starting the application."
    )
    st.stop()

# --------------------------------------------------
# LOAD SAVED MODEL AND PREPROCESSING
# --------------------------------------------------
@st.cache_resource
def load_model_and_preprocessing(model_file, prep_file):
    loaded_model = tf.keras.models.load_model(model_file)
    loaded_prep = joblib.load(prep_file)
    return loaded_model, loaded_prep

model, prep = load_model_and_preprocessing(model_path, prep_path)

THRESHOLD = float(prep["threshold"])
FEATURE_COLS = prep["feature_cols"]
IMPUTER = prep["imputer"]
SCALER = prep["scaler"]
CONTINUOUS_INDICES = prep["continuous_indices"]

# --------------------------------------------------
# INPUT FEATURES
# --------------------------------------------------
INPUT_COLUMNS = [
    "age",
    "gender",
    "heart_rate",
    "nibp_systolic",
    "nibp_diastolic",
    "nibp_mean",
    "respiratory_rate",
    "spo2",
    "temperature_c",
    "urine_output_ml",
    "creatinine_mg_dl",
    "bilirubin_mg_dl",
    "platelet_count",
    "gcs_eye",
    "gcs_verbal",
    "gcs_motor",
    "gcs_total",
    "pf_ratio",
    "vasopressor_active"
]

NUMERIC_COLUMNS = [c for c in INPUT_COLUMNS if c != "gender"]

MISSING_COLUMN_MAP = {
    "heart_rate_missing": "heart_rate",
    "nibp_systolic_missing": "nibp_systolic",
    "nibp_diastolic_missing": "nibp_diastolic",
    "nibp_mean_missing": "nibp_mean",
    "respiratory_rate_missing": "respiratory_rate",
    "spo2_missing": "spo2",
    "temperature_missing": "temperature_c",
    "urine_output_missing": "urine_output_ml",
    "creatinine_missing": "creatinine_mg_dl",
    "bilirubin_missing": "bilirubin_mg_dl",
    "platelet_missing": "platelet_count",
    "gcs_eye_missing": "gcs_eye",
    "gcs_verbal_missing": "gcs_verbal",
    "gcs_motor_missing": "gcs_motor",
    "pf_ratio_missing": "pf_ratio"
}

VALUE_LIMITS = {
    "heart_rate": (0, 300),
    "nibp_systolic": (0, 300),
    "nibp_diastolic": (0, 200),
    "nibp_mean": (0, 250),
    "respiratory_rate": (0, 100),
    "spo2": (0, 100),
    "temperature_c": (25, 45),
    "urine_output_ml": (0, 20000),
    "creatinine_mg_dl": (0, 30),
    "bilirubin_mg_dl": (0, 100),
    "platelet_count": (0, 2000),
    "gcs_eye": (1, 4),
    "gcs_verbal": (1, 5),
    "gcs_motor": (1, 6),
    "gcs_total": (3, 15),
    "pf_ratio": (0, 800),
    "vasopressor_active": (0, 1)
}

# --------------------------------------------------
# LOAD DEMONSTRATION SAMPLES
# --------------------------------------------------
@st.cache_data
def load_demo_file(path):
    return pd.read_csv(path)

if not positive_path or not negative_path:
    st.error(
        "Demo CSV files are missing. Please restore both "
        "SepsisGuard demo CSV files."
    )
    st.stop()

positive_demo = load_demo_file(positive_path)
negative_demo = load_demo_file(negative_path)

# --------------------------------------------------
# DISPLAY MISSING VALUES WITHOUT CHANGING MODEL DATA
# --------------------------------------------------
def display_observations(data):
    shown = data.copy().astype(object)
    shown = shown.where(pd.notna(shown), "Not recorded")
    shown = shown.replace({
        "None": "Not recorded",
        "none": "Not recorded",
        "nan": "Not recorded",
        "NaN": "Not recorded"
    })
    return shown

# --------------------------------------------------
# VALIDATE PATIENT INPUT
# --------------------------------------------------
def validate_patient_data(data):
    errors = []

    if len(data) != 6:
        errors.append(
            "Exactly six hourly observation rows are required."
        )
        return errors

    missing_columns = [
        c for c in INPUT_COLUMNS if c not in data.columns
    ]

    if missing_columns:
        errors.append(
            "Missing required columns: " + ", ".join(missing_columns)
        )
        return errors

    data = data[INPUT_COLUMNS].copy()

    # Age is required
    age = pd.to_numeric(data["age"], errors="coerce")
    if age.isna().any():
        errors.append("Age is required for all six records.")
    elif ((age < 18) | (age > 120)).any():
        errors.append("Age must be between 18 and 120 years.")
    elif age.nunique() != 1:
        errors.append("Age must remain the same across all six records.")

    # Gender is required and must remain consistent
    gender = data["gender"].astype(str).str.strip().str.upper()
    if not gender.isin(["M", "F"]).all():
        errors.append("Gender must be M or F in all six records.")
    elif gender.nunique() != 1:
        errors.append("Gender must remain the same across all six records.")

    # Numeric measurements: blanks are allowed
    for col in NUMERIC_COLUMNS:
        original = data[col]
        converted = pd.to_numeric(original, errors="coerce")

        nonblank = (
            original.notna()
            & original.astype(str).str.strip().ne("")
            & ~original.astype(str).str.strip().str.lower().isin(
                ["none", "nan"]
            )
        )

        if (nonblank & converted.isna()).any():
            errors.append(
                f"{col}: enter a valid number or leave it blank."
            )
            continue

        if col in VALUE_LIMITS:
            low, high = VALUE_LIMITS[col]
            invalid = converted.notna() & (
                (converted < low) | (converted > high)
            )
            if invalid.any():
                errors.append(
                    f"{col}: values must be between {low} and {high}."
                )

        if col in [
            "gcs_eye", "gcs_verbal", "gcs_motor", "gcs_total",
            "vasopressor_active"
        ]:
            fractional = converted.notna() & (
                converted % 1 != 0
            )
            if fractional.any():
                errors.append(
                    f"{col}: values must be whole numbers."
                )

    # GCS consistency when all three components are available
    eye = pd.to_numeric(data["gcs_eye"], errors="coerce")
    verbal = pd.to_numeric(data["gcs_verbal"], errors="coerce")
    motor = pd.to_numeric(data["gcs_motor"], errors="coerce")
    total = pd.to_numeric(data["gcs_total"], errors="coerce")

    complete_gcs = (
        eye.notna() & verbal.notna() & motor.notna() & total.notna()
    )
    inconsistent_gcs = complete_gcs & (
        total != eye + verbal + motor
    )

    if inconsistent_gcs.any():
        errors.append(
            "GCS total must equal eye + verbal + motor "
            "when all four values are recorded."
        )

    return errors

# --------------------------------------------------
# PREPROCESS AND PREDICT
# --------------------------------------------------
def predict_patient(data):
    raw = data[INPUT_COLUMNS].copy().reset_index(drop=True)

    # Convert numeric fields while preserving missing values
    for col in NUMERIC_COLUMNS:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # Construct the exact saved feature order
    features = pd.DataFrame(index=raw.index)

    for col in prep["measurement_features"]:
        if col == "gender_encoded":
            continue
        features[col] = raw[col]

    features["gender_encoded"] = (
        raw["gender"].astype(str).str.upper().map(
            {"M": 1, "F": 0}
        )
    )

    # Missingness indicators are generated BEFORE imputation
    for missing_col, source_col in MISSING_COLUMN_MAP.items():
        features[missing_col] = raw[source_col].isna().astype(float)

    features = features[FEATURE_COLS].copy()

    values = features.to_numpy(dtype=float)

    # Apply the saved training-set imputer and scaler
    values[:, CONTINUOUS_INDICES] = IMPUTER.transform(
        values[:, CONTINUOUS_INDICES]
    )

    values[:, CONTINUOUS_INDICES] = SCALER.transform(
        values[:, CONTINUOUS_INDICES]
    )

    values = np.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    sequence = values.reshape(1, 6, 34)

    score = float(model.predict(sequence, verbose=0)[0][0])
    prediction = int(score >= THRESHOLD)

    return score, prediction

# --------------------------------------------------
# INPUT MODE
# --------------------------------------------------
st.divider()
st.header("Patient Observation Input")

mode = st.radio(
    "Choose input method",
    ["Demo Sample", "Manual Entry", "CSV Upload"],
    horizontal=True
)

patient_data = None
ready_to_predict = False

# --------------------------------------------------
# MODE 1: DEMO SAMPLE
# --------------------------------------------------
if mode == "Demo Sample":
    st.write(
        "Use an authentic six-hour example from the held-out test data."
    )

    sample_choice = st.selectbox(
        "Select demonstration example",
        ["Positive example", "Negative example"]
    )

    if sample_choice == "Positive example":
        patient_data = positive_demo.copy()
    else:
        patient_data = negative_demo.copy()

    st.write("### Six-hour patient observations")
    st.caption("Missing measurements are shown as Not recorded.")
    st.dataframe(
        display_observations(patient_data),
        use_container_width=True
    )

    ready_to_predict = st.button(
        "Predict Sepsis Risk",
        type="primary",
        use_container_width=True
    )

# --------------------------------------------------
# MODE 2: MANUAL ENTRY
# --------------------------------------------------
elif mode == "Manual Entry":
    st.write(
        "Start with a sample and edit the patient observations. "
        "Keep the six rows in chronological hourly order."
    )

    starting_choice = st.selectbox(
        "Starting example",
        ["Positive example", "Negative example"]
    )

    starting_data = (
        positive_demo.copy()
        if starting_choice == "Positive example"
        else negative_demo.copy()
    )

    st.write("### Edit six hourly observations")
    st.caption(
        "You can change values or leave a measurement blank if it "
        "was not recorded. Blank cells are treated as missing."
    )

    patient_data = st.data_editor(
        starting_data[INPUT_COLUMNS],
        use_container_width=True,
        num_rows="fixed",
        hide_index=True,
        key="manual_patient_editor"
    )

    ready_to_predict = st.button(
        "Validate and Predict",
        type="primary",
        use_container_width=True
    )

# --------------------------------------------------
# MODE 3: CSV UPLOAD
# --------------------------------------------------
elif mode == "CSV Upload":
    st.write(
        "Upload a CSV file containing exactly six hourly observations "
        "and the 19 required input columns."
    )

    st.write("### Download example CSV files")

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "Download positive example",
            positive_demo.to_csv(index=False),
            file_name="SepsisGuard_Positive_Demo.csv",
            mime="text/csv"
        )

    with col2:
        st.download_button(
            "Download negative example",
            negative_demo.to_csv(index=False),
            file_name="SepsisGuard_Negative_Demo.csv",
            mime="text/csv"
        )

    uploaded_file = st.file_uploader(
        "Upload patient observation CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            patient_data = pd.read_csv(uploaded_file)

            st.write("### Uploaded observations")
            st.dataframe(
                display_observations(patient_data),
                use_container_width=True
            )

            ready_to_predict = st.button(
                "Validate and Predict",
                type="primary",
                use_container_width=True
            )

        except Exception as exc:
            st.error(f"Unable to read the CSV file: {exc}")

# --------------------------------------------------
# VALIDATION AND RESULT
# --------------------------------------------------
if ready_to_predict and patient_data is not None:
    errors = validate_patient_data(patient_data)

    if errors:
        st.error("Please correct the following input problems:")
        for error in errors:
            st.write(f"• {error}")

    else:
        try:
            score, prediction = predict_patient(patient_data)

            st.divider()
            st.header("SepsisGuard Prediction Result")

            if prediction == 1:
                st.error("⚠️ MODEL ALERT GENERATED")
                st.subheader(
                    "Further clinical assessment recommended"
                )
                st.write(
                    "The model detected a pattern that crosses its "
                    "alert threshold."
                )
            else:
                st.success("NO MODEL ALERT")
                st.subheader("No alert generated")
                st.write(
                    "The model did not detect a pattern that crosses "
                    "its alert threshold. This does not rule out sepsis."
                )

            st.caption(
                "SepsisGuard is a research prototype, not a diagnostic "
                "tool. Its output must not be used alone to make "
                "clinical decisions."
            )

            with st.expander("Technical Details (for judges)"):
                st.write(f"Raw model score: {score:.4f}")
                st.write(f"Decision threshold: {THRESHOLD:.4f}")
                st.write(
                    "The raw model score is not a calibrated probability. "
                    "The threshold was selected using validation data."
                )

        except Exception as exc:
            st.error(
                "Prediction could not be completed. "
                "Please check the input data and restored model files."
            )
            st.exception(exc)

# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------
st.divider()

with st.expander("About the SepsisGuard model"):
    st.write("**Model:** Two-layer GRU")
    st.write("**Input:** Six hourly records, 34 processed features")
    st.write("**Prediction horizon:** Next six hours")
    st.write("**Baseline:** Logistic regression")
    st.write("**Dataset:** MIMIC-IV v3.1")

    metrics_path = (
        "/content/SepsisGuard_Restored/SepsisGuard_test_metrics.json"
    )

    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                metrics = json.load(f)

            st.write("### Held-out test results")

            metric_labels = [
                ("AUROC", "auroc"),
                ("AUPRC", "auprc"),
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("F1 score", "f1"),
                ("Specificity", "specificity")
            ]

            for label, key in metric_labels:
                if key in metrics:
                    st.write(f"**{label}:** {metrics[key]}")

        except Exception:
            st.info("Test metrics file could not be displayed.")

st.caption(
    "For academic research and demonstration only. "
    "Not approved for diagnosis or clinical decision-making."
)
