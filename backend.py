import os
import sys
import importlib.util
import joblib
import pandas as pd
import numpy as np

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
UTILS_DIR = os.path.join(PROJECT_ROOT, "utils")

CLASS_DIR = os.path.join(MODELS_DIR, "classification", "student3_outputs")
REG_DIR = os.path.join(MODELS_DIR, "regression", "Student5_Regression_Deployment")
CLUSTER_DIR = os.path.join(MODELS_DIR, "clustering", "clustering_outputs")

if UTILS_DIR not in sys.path:
    sys.path.insert(0, UTILS_DIR)

from preprocessing import prepare_student
from clustering_inference import load_clustering_model, predict_cluster

# Load Classification Models
CLASSIFICATION_MODELS = {
    "math_no_G1G2": os.path.join(CLASS_DIR, "math_no_G1G2_best_model.joblib"),
    "math_with_G1G2": os.path.join(CLASS_DIR, "math_with_G1G2_best_model.joblib"),
    "portuguese_no_G1G2": os.path.join(CLASS_DIR, "portuguese_no_G1G2_best_model.joblib"),
    "portuguese_with_G1G2": os.path.join(CLASS_DIR, "portuguese_with_G1G2_best_model.joblib")
}

CLASSIFIERS = {
    name: joblib.load(path)
    for name, path in CLASSIFICATION_MODELS.items()
}

# Load Regression Models & Helper
REGRESSION_MODELS = {
    "math": os.path.join(REG_DIR, "models", "best_math_model.joblib"),
    "portuguese": os.path.join(REG_DIR, "models", "best_portuguese_model.joblib")
}

REGRESSORS = {
    name: joblib.load(path)
    for name, path in REGRESSION_MODELS.items()
}

REGRESSION_HELPER_PATH = os.path.join(REG_DIR, "inference.py")
spec = importlib.util.spec_from_file_location("student5_regression_inference", REGRESSION_HELPER_PATH)
regression_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regression_module)

# Load Clustering Model
CLUSTER_MODEL_PATH = os.path.join(CLUSTER_DIR, "student_clusters_model.joblib")
CLUSTER_ARTIFACT = load_clustering_model(CLUSTER_MODEL_PATH)

RISK_LABELS = {
    "high": "High Risk",
    "medium": "Medium Risk",
    "low": "Low Risk"
}


def prepare_input(student_data, use_grades=False):
    return prepare_student(student_data, use_grades=use_grades)


def predict_risk(student_data, subject="math", use_grades=False):
    subject = subject.lower()
    if subject not in ["math", "portuguese"]:
        raise ValueError("Subject must be math or portuguese.")

    key = f"{subject}_{'with' if use_grades else 'no'}_G1G2"
    prepared = prepare_input(student_data, use_grades=use_grades)

    preprocessor_path = os.path.join(DATA_DIR, f"{key}_preprocessor.joblib")
    preprocessor = joblib.load(preprocessor_path)

    transformed = preprocessor.transform(prepared)
    transformed = pd.DataFrame(
        transformed,
        columns=preprocessor.get_feature_names_out(),
        index=prepared.index
    )

    model = CLASSIFIERS[key]
    probabilities = model.predict_proba(transformed)[0]
    predicted_class = str(model.classes_[probabilities.argmax()])

    return {
        "subject": subject,
        "use_grades": use_grades,
        "predicted_risk": predicted_class,
        "risk_label": RISK_LABELS.get(predicted_class, predicted_class),
        "probabilities": {
            str(label): float(prob)
            for label, prob in zip(model.classes_, probabilities)
        },
        "model": key
    }


def predict_grade(student_data, subject="math"):
    subject = subject.lower()
    if subject not in ["math", "portuguese"]:
        raise ValueError("Subject must be math or portuguese.")

    prepared = prepare_input(student_data, use_grades=False)
    prediction = regression_module.predict_grade(subject, prepared)

    if hasattr(prediction, "iloc"):
        prediction = prediction.iloc[0]
    if isinstance(prediction, (list, tuple, np.ndarray)):
        prediction = np.asarray(prediction).reshape(-1)[0]

    return {
        "subject": subject,
        "predicted_G3": float(prediction),
        "pass_prediction": bool(float(prediction) >= 10)
    }


def predict_student_cluster(student_data, mode="k4"):
    prepared = prepare_input(student_data, use_grades=False)
    result = predict_cluster(prepared, CLUSTER_ARTIFACT, mode=mode)
    return result.iloc[0].to_dict()


def analyze_student(student_data, subject="math", use_grades=False, cluster_mode="k4"):
    return {
        "classification": predict_risk(student_data, subject, use_grades),
        "regression": predict_grade(student_data, subject),
        "clustering": predict_student_cluster(student_data, cluster_mode)
    }
