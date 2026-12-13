
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def predict_grade(subject, student_data):
    """
    Predict G3 for Math or Portuguese.

    student_data must be a DataFrame containing the exact
    34 input features expected by the selected preprocessor.

    Values and engineered features must follow the original
    Student 2 preprocessing rules.
    """

    subject = subject.strip().lower()

    if subject not in ["math", "portuguese"]:
        raise ValueError("Subject must be Math or Portuguese.")

    preprocessor_path = os.path.join(
        BASE_DIR, "preprocessors",
        f"{subject}_no_G1G2_preprocessor.joblib"
    )

    model_path = os.path.join(
        BASE_DIR, "models",
        f"best_{subject}_model.joblib"
    )

    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)

    expected_columns = list(preprocessor.feature_names_in_)

    if not isinstance(student_data, pd.DataFrame):
        raise TypeError("student_data must be a pandas DataFrame.")

    missing = [
        col for col in expected_columns
        if col not in student_data.columns
    ]

    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    X_raw = student_data[expected_columns].copy()

    X_processed = preprocessor.transform(X_raw)

    output_columns = list(preprocessor.get_feature_names_out())

    X_processed = pd.DataFrame(
        X_processed,
        columns=output_columns,
        index=X_raw.index
    )

    return model.predict(X_processed)
