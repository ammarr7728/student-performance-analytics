import numpy as np
import pandas as pd
import joblib

DISCLAIMER = (
    "Behaviour-pattern groups are approximate descriptions, "
    "not confirmed classifications of a student. "
    "The 4-group solution is only moderately stable; "
    "the 2-group split is more stable."
)


def load_clustering_model(model_path):
    return joblib.load(model_path)


def prepare_cluster_inputs(raw, art):
    df = pd.DataFrame(raw).copy()
    features = art["behaviour_features"]

    if "absences_log" not in df.columns:
        if "absences" not in df.columns:
            raise ValueError("Provide absences (raw count) or absences_log.")
        absences = pd.to_numeric(df["absences"], errors="coerce")
        if absences.isna().any() or (absences < 0).any():
            raise ValueError("absences must be numbers >= 0")
        df["absences_log"] = np.log1p(absences)

    for column, mapping in art["binary_map"].items():
        if column in df.columns and not pd.api.types.is_numeric_dtype(df[column]):
            values = df[column].astype(str).str.lower()
            invalid = set(values) - set(mapping)
            if invalid:
                raise ValueError(f"{column}: unexpected values {sorted(invalid)}")
            df[column] = values.map(mapping)

    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    X = df[features].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("Non-numeric or empty values in: " + ", ".join(X.columns[X.isna().any()]))

    for column in features:
        low = art["input_schema"][column]["valid_min"]
        high = art["input_schema"][column]["valid_max"]
        if (X[column] < low).any():
            raise ValueError(f"{column} must be >= {low}")
        if high is not None and (X[column] > high).any():
            raise ValueError(f"{column} must be <= {high}")

    return X


def predict_cluster(raw, art, mode="k4"):
    X = prepare_cluster_inputs(raw, art)

    if mode == "k4":
        pipeline = art["pipeline"]
        id_map = art["id_map"]
        names = art["cluster_names"]
    elif mode == "k2":
        pipeline = art["coarse_pipeline"]
        id_map = art["coarse_id_map"]
        names = art["coarse_names"]
    else:
        raise ValueError("mode must be 'k4' or 'k2'")

    # NumPy-compatible StandardScaler + KMeans inference
    scaler = pipeline.named_steps["scale"]
    kmeans = pipeline.named_steps["km"]

    values = X.to_numpy(dtype=np.float64)
    scaled = (values - scaler.mean_) / scaler.scale_
    centers = kmeans.cluster_centers_

    distances = ((scaled[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    nearest = distances.argmin(axis=1)
    cluster_ids = np.array([id_map[int(index)] for index in nearest])

    # Euclidean distances for accurate border margin calculation
    euclidean_distances = np.sqrt(np.maximum(distances, 0))
    sorted_distances = np.sort(euclidean_distances, axis=1)
    margin = (
        (sorted_distances[:, 1] - sorted_distances[:, 0])
        / np.maximum(sorted_distances[:, 1], 1e-12)
    ).round(3)

    schema = art["input_schema"]
    train_min = pd.Series({column: schema[column]["train_min"] for column in X.columns})
    train_max = pd.Series({column: schema[column]["train_max"] for column in X.columns})
    outside = ((X < train_min) | (X > train_max)).any(axis=1)

    return pd.DataFrame({
        "cluster": cluster_ids,
        "cluster_description": [names[int(cluster_id)] for cluster_id in cluster_ids],
        "border_margin": margin,
        "outside_training_range": outside.values,
        "note": DISCLAIMER
    }, index=X.index)
