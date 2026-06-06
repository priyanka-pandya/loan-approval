import pandas as pd
import numpy as np


# ─── EXPECTED FEATURE COLUMNS (must match CSV exactly) ────────────────────────
# These are the columns the model will be trained and predicted on.
FEATURE_COLS = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
    "person_gender_male",
    "person_education_Bachelor",
    "person_education_Doctorate",
    "person_education_High_School",     # space → underscore (see clean_columns)
    "person_education_Master",
    "person_home_ownership_OTHER",
    "person_home_ownership_OWN",
    "person_home_ownership_RENT",
    "loan_intent_EDUCATION",
    "loan_intent_HOMEIMPROVEMENT",
    "loan_intent_MEDICAL",
    "loan_intent_PERSONAL",
    "loan_intent_VENTURE",
    "previous_loan_defaults_on_file_Yes",
    "loan_income_ratio",                # engineered feature
]

TARGET_COL = "loan_status"


# ─── STEP 1: LOAD ─────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load CSV and do a basic shape/dtype report."""
    df = pd.read_csv(path)
    print(f"[load]  Shape     : {df.shape}")
    print(f"[load]  Columns   : {df.columns.tolist()}")
    print(f"[load]  Dtypes    :\n{df.dtypes}\n")
    return df


# ─── STEP 2: CLEAN COLUMN NAMES ───────────────────────────────────────────────
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip whitespace and replace internal spaces with underscores.
    We do NOT lowercase — column names like 'Bachelor', 'EDUCATION', 'Yes'
    must stay as-is to match one-hot encoded values from the original dataset.
    """
    df.columns = df.columns.str.strip().str.replace(" ", "_", regex=False)
    print(f"[clean] Columns after cleaning: {df.columns.tolist()}\n")
    return df


# ─── STEP 3: HANDLE MISSING VALUES ────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Targeted missing value strategy:
    - Numeric columns  → fill with median (robust to outliers)
    - Binary/one-hot   → fill with 0 (most common value for indicator columns)
    - DO NOT use ffill blindly — it propagates wrong values row-to-row.
    """
    missing_before = df.isnull().sum()
    print(f"[missing] Missing values before:\n{missing_before[missing_before > 0]}\n")

    # Identify one-hot / binary columns (only 0 and 1 as values)
    binary_cols = [
        col for col in df.columns
        if df[col].dropna().isin([0, 1]).all()
    ]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in binary_cols
                    and c != TARGET_COL]

    # Fill numeric with median
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  [missing] '{col}' filled with median = {median_val:.4f}")

    # Fill binary/one-hot with 0
    for col in binary_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(0)
            print(f"  [missing] '{col}' filled with 0")

    print(f"\n[missing] Missing values after: {df.isnull().sum().sum()}\n")
    return df


# ─── STEP 4: OUTLIER CAPPING ──────────────────────────────────────────────────
def cap_outliers(df: pd.DataFrame,
                 cols: list,
                 lower_q: float = 0.01,
                 upper_q: float = 0.99) -> pd.DataFrame:
    """
    Cap extreme values using percentile-based Winsorization.
    Values below 1st percentile or above 99th percentile are clipped.
    Applied only to continuous numeric columns.
    """
    for col in cols:
        if col not in df.columns:
            continue
        lo = df[col].quantile(lower_q)
        hi = df[col].quantile(upper_q)
        before_count = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = df[col].clip(lower=lo, upper=hi)
        print(f"  [outlier] '{col}' clipped to [{lo:.2f}, {hi:.2f}] "
              f"— {before_count} values affected")

    print()
    return df


# ─── STEP 5: FEATURE ENGINEERING ──────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new meaningful features.
    loan_income_ratio: how much of income is being borrowed.
    Protected against division by zero.
    """
    if "loan_amnt" in df.columns and "person_income" in df.columns:
        df["loan_income_ratio"] = np.where(
            df["person_income"] > 0,
            df["loan_amnt"] / df["person_income"],
            0.0
        )
        # Cap extreme ratios (e.g. ratio > 10 is unrealistic)
        df["loan_income_ratio"] = df["loan_income_ratio"].clip(upper=10.0)
        print(f"[feature] 'loan_income_ratio' created. "
              f"Stats: min={df['loan_income_ratio'].min():.3f}, "
              f"max={df['loan_income_ratio'].max():.3f}, "
              f"mean={df['loan_income_ratio'].mean():.3f}\n")
    return df


# ─── STEP 6: VALIDATE COLUMNS ─────────────────────────────────────────────────
def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check that all expected feature columns are present.
    Raises a clear error if anything is missing — avoids silent failures
    during model training or prediction.
    """
    missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
    extra_cols   = [c for c in df.columns
                    if c not in FEATURE_COLS and c != TARGET_COL]

    if missing_cols:
        raise ValueError(
            f"[validate] MISSING columns in dataset: {missing_cols}\n"
            "Check your CSV column names match FEATURE_COLS exactly."
        )
    if extra_cols:
        print(f"[validate] Extra columns (will be ignored): {extra_cols}")

    print("[validate] All expected feature columns present ✓\n")
    return df


# ─── MAIN PIPELINE ────────────────────────────────────────────────────────────
def load_and_preprocess(path: str):
    """
    Full preprocessing pipeline.
    Returns:
        X (pd.DataFrame) : features ready for model training
        y (pd.Series)    : target column (loan_status)
    """
    print("=" * 55)
    print("  PREPROCESSING PIPELINE")
    print("=" * 55 + "\n")

    # Step 1: Load
    df = load_data(path)

    # Step 2: Clean column names (strip + space → underscore, no lowercase)
    df = clean_columns(df)

    # Step 3: Handle missing values (targeted strategy)
    df = handle_missing(df)

    # Step 4: Cap outliers for continuous numeric columns only
    continuous_cols = [
        "person_age", "person_income", "person_emp_exp",
        "loan_amnt", "loan_int_rate", "cb_person_cred_hist_length",
        "credit_score"
    ]
    print("[outlier] Capping outliers...")
    df = cap_outliers(df, cols=continuous_cols)

    # Step 5: Feature engineering
    df = engineer_features(df)

    # Step 6: Validate all expected columns are present
    df = validate_features(df)

    # Step 7: Separate features and target
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    print(f"[done] Final X shape : {X.shape}")
    print(f"[done] Target distribution:\n{y.value_counts()}\n")
    print(f"[done] Class balance (%):\n"
          f"{round(y.value_counts(normalize=True) * 100, 2)}\n")

    return X, y