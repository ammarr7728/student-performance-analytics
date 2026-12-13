import os
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META_PATH = os.path.join(BASE_DIR, "data", "meta.joblib")
META = joblib.load(META_PATH)

BINARY_MAP = META["BINARY_MAP"]

RAW_COLUMNS = [
    "age", "absences_log", "Medu", "Fedu",
    "studytime", "traveltime", "famrel", "freetime",
    "goout", "Dalc", "Walc", "health", "failures",
    "alcohol_total", "parent_edu", "support_total",
    "school", "sex", "address", "famsize", "Pstatus",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
    "has_failed", "Mjob", "Fjob", "reason", "guardian"
]

GRADE_COLUMNS = ["G1", "G2", "grade_trend"]

NOMINAL_ALLOWED = {
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"]
}


def prepare_student(raw_data, use_grades=False):
    """
    Prepare one student's raw data for the project models.
    raw_data: dictionary or one-row pandas DataFrame
    use_grades: True for classification models that require G1 and G2
    """
    if isinstance(raw_data, dict):
        df = pd.DataFrame([raw_data])
    elif isinstance(raw_data, pd.DataFrame):
        df = raw_data.copy()
    else:
        raise TypeError("Input must be a dictionary or pandas DataFrame.")

    if len(df) != 1:
        raise ValueError("Exactly one student record is required.")

    df = df.reset_index(drop=True)

    # Convert categorical binary values using the original project mapping.
    for col, mapping in BINARY_MAP.items():
        if col not in df.columns:
            continue
        value = df.at[0, col]
        if pd.isna(value):
            raise ValueError(f"Missing value: {col}")

        if isinstance(value, str):
            normalized = value.strip()
            if normalized in ("0", "1"):
                df.at[0, col] = int(normalized)
            else:
                normalized_map = {str(k).strip().lower(): v for k, v in mapping.items()}
                key = normalized.lower()
                if key not in normalized_map:
                    raise ValueError(
                        f"Invalid value '{value}' for {col}. Expected one of {list(mapping.keys())} or 0/1."
                    )
                df.at[0, col] = normalized_map[key]
        elif value in (0, 1):
            df.at[0, col] = int(value)
        else:
            raise ValueError(f"Invalid binary value for {col}: {value}")

    # Convert absences to log1p if absences_log is not already supplied.
    if "absences_log" not in df.columns:
        if "absences" not in df.columns:
            raise ValueError("Provide either absences or absences_log.")
        absences = pd.to_numeric(df["absences"], errors="coerce")
        if absences.isna().any() or (absences < 0).any():
            raise ValueError("Absences must be a non-negative number.")
        df["absences_log"] = np.log1p(absences)

    # Derived features
    if "Dalc" in df.columns and "Walc" in df.columns:
        df["alcohol_total"] = pd.to_numeric(df["Dalc"], errors="coerce") + pd.to_numeric(df["Walc"], errors="coerce")

    if "Medu" in df.columns and "Fedu" in df.columns:
        df["parent_edu"] = (pd.to_numeric(df["Medu"], errors="coerce") + pd.to_numeric(df["Fedu"], errors="coerce")) / 2

    if "failures" in df.columns:
        failures = pd.to_numeric(df["failures"], errors="coerce")
        df["has_failed"] = (failures > 0).astype(int)

    support_cols = ["schoolsup", "famsup", "paid"]
    if all(col in df.columns for col in support_cols):
        df["support_total"] = sum(pd.to_numeric(df[col], errors="coerce") for col in support_cols)

    # Validate nominal categories
    for col, allowed in NOMINAL_ALLOWED.items():
        if col not in df.columns:
            continue
        value = str(df.at[0, col]).strip().lower()
        if value not in allowed:
            raise ValueError(f"Invalid value '{value}' for {col}. Allowed values: {allowed}")
        df.at[0, col] = value

    # Validate required base features
    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    if use_grades:
        grade_missing = [col for col in ["G1", "G2"] if col not in df.columns]
        if grade_missing:
            raise ValueError(f"G1 and G2 are required for this model: {grade_missing}")

        df["G1"] = pd.to_numeric(df["G1"], errors="coerce")
        df["G2"] = pd.to_numeric(df["G2"], errors="coerce")
        df["grade_trend"] = df["G2"] - df["G1"]
        ordered_columns = RAW_COLUMNS[:16] + GRADE_COLUMNS + RAW_COLUMNS[16:]
    else:
        ordered_columns = RAW_COLUMNS

    result = df[ordered_columns].copy()
    for col in result.columns:
        if col not in NOMINAL_ALLOWED:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    if result.isnull().any().any():
        bad_columns = result.columns[result.isnull().any()].tolist()
        raise ValueError(f"Missing or invalid values in: {bad_columns}")

    return result
