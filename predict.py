import os
import pickle
import pandas as pd

# Import the single source of truth for feature order.
# This guarantees predict.py always uses the exact same columns
# and order that the model was trained on.
from preprocess import FEATURE_COLS

# ─── MODEL PATH ───────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join("model", "loan_model.pkl")

# ─── LAZY MODEL LOADER ────────────────────────────────────────────────────────
# Load model only when first prediction is made, not at import time.
# This prevents the app from crashing if model file doesn't exist yet.
_model = None

def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at '{MODEL_PATH}'.\n"
                "Please run train.py first to generate the model."
            )
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
        print(f"[predict] Model loaded from {MODEL_PATH}")
    return _model


# ─── VALIDATE INPUT ───────────────────────────────────────────────────────────
def validate_input(input_dict: dict) -> list:
    """
    Check that all required features are present in input_dict.
    Returns a list of any missing columns so the caller can handle them.
    """
    missing = [col for col in FEATURE_COLS if col not in input_dict]
    if missing:
        print(f"[predict] WARNING — missing features (will default to 0): {missing}")
    return missing


# ─── MAIN PREDICT FUNCTION ────────────────────────────────────────────────────
def predict_loan(input_dict: dict) -> dict:
    """
    Predict loan approval from a dictionary of applicant features.

    Parameters
    ----------
    input_dict : dict
        Keys must match FEATURE_COLS from preprocess.py exactly.
        Example key: 'person_education_Bachelor' (not 'person_education_bachelor')

    Returns
    -------
    dict with:
        'prediction'   : int  — 1 = Approved, 0 = Rejected
        'approve_prob' : float — probability of approval (0.0 to 1.0)
        'reject_prob'  : float — probability of rejection (0.0 to 1.0)
        'label'        : str  — 'Approved' or 'Rejected'
    """
    model = get_model()

    # Validate — warn about missing columns, don't silently fail
    validate_input(input_dict)

    # Build DataFrame in exact feature order the model was trained on.
    # Using a DataFrame (not a numpy array) preserves column names,
    # preventing sklearn feature-name mismatch warnings.
    row = {col: input_dict.get(col, 0) for col in FEATURE_COLS}
    input_df = pd.DataFrame([row], columns=FEATURE_COLS)

    # Predict class and probability
    prediction   = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]   # [reject_prob, approve_prob]
    approve_prob  = round(float(probabilities[1]), 4)
    reject_prob   = round(float(probabilities[0]), 4)

    return {
        "prediction":   prediction,
        "approve_prob": approve_prob,
        "reject_prob":  reject_prob,
        "label":        "Approved" if prediction == 1 else "Rejected",
    }