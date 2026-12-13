# Inference helper for the student behaviour-cluster model (for the deployment app)
import warnings
import joblib, numpy as np, pandas as pd

DISCLAIMER = ("Behaviour-pattern groups are approximate descriptions, not confirmed classifications of a student. "
              "The 4-group solution is only moderately stable; the 2-group split is more stable.")

def load_model(path='student_clusters_model.joblib'):
    art = joblib.load(path)
    import sklearn
    if art['versions']['scikit-learn'] != sklearn.__version__:
        warnings.warn(f"model trained with scikit-learn {art['versions']['scikit-learn']}, running {sklearn.__version__}")
    return art

def prepare_inputs(raw, art):
    # Raw form values -> DataFrame with exactly art['behaviour_features'], in training order. Raises ValueError on bad input.
    df = pd.DataFrame(raw).copy()
    feats = art['behaviour_features']
    if 'absences_log' not in df.columns:
        if 'absences' not in df.columns: raise ValueError('provide `absences` (raw count) or `absences_log`')
        a = pd.to_numeric(df['absences'], errors='coerce')
        if a.isna().any() or (a < 0).any(): raise ValueError('absences must be numbers >= 0')
        df['absences_log'] = np.log1p(a)
    for c, m in art['binary_map'].items():
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            low = df[c].astype(str).str.lower(); bad = set(low) - set(m)
            if bad: raise ValueError(f'{c}: unexpected values {sorted(bad)}; allowed {sorted(m)} or 0/1')
            df[c] = low.map(m)
    missing = [c for c in feats if c not in df.columns]
    if missing: raise ValueError(f'missing input columns: {missing}')
    X = df[feats].apply(pd.to_numeric, errors='coerce')
    if X.isna().any().any(): raise ValueError('non-numeric or empty values in: ' + ', '.join(X.columns[X.isna().any()]))
    for c in feats:
        lo, hi = art['input_schema'][c]['valid_min'], art['input_schema'][c]['valid_max']
        if (X[c] < lo).any() or (hi is not None and (X[c] > hi).any()): raise ValueError(f'{c} must be between {lo} and {hi}')
    return X

def assign(raw, art, model='k4'):
    # model='k4' (four approximate groups) or 'k2' (coarser, more stable split)
    X = prepare_inputs(raw, art)
    if model == 'k4': pipe, idm, names = art['pipeline'], art['id_map'], art['cluster_names']
    else:             pipe, idm, names = art['coarse_pipeline'], art['coarse_id_map'], art['coarse_names']
    d = pipe.named_steps['km'].transform(pipe.named_steps['scale'].transform(X))
    cid = np.array([idm[i] for i in d.argmin(axis=1)]); srt = np.sort(d, axis=1)
    sc = art['input_schema']
    lo = pd.Series({c: sc[c]['train_min'] for c in X.columns}); hi = pd.Series({c: sc[c]['train_max'] for c in X.columns})
    outside = ((X < lo) | (X > hi)).any(axis=1)
    return pd.DataFrame({'cluster': cid, 'cluster_description': [names[c] for c in cid], 'border_margin': ((srt[:, 1] - srt[:, 0]) / srt[:, 1]).round(3),
                         'outside_training_range': outside.values, 'note': DISCLAIMER}, index=X.index)
