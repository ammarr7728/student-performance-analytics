
# Student 5 - Regression Modeling

## Objective
Predict final student grade (G3) for Math and Portuguese,
without using G1 or G2 as model input features.

## Selected Models
- Math: Tuned Random Forest
- Portuguese: Tuned Random Forest

## Final Test Results

| Subject | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Math | 3.1944 | 4.1708 | 0.1109 |
| Portuguese | 2.3085 | 3.3860 | 0.0679 |

## Inference Pipeline

1. Prepare the 34 expected input features.
2. Apply the matching subject preprocessor.
3. Obtain 47 processed features.
4. Pass them to the selected regression model.
5. Return the predicted G3 grade.

## Required Input Features

age, absences_log, Medu, Fedu, studytime, traveltime,
famrel, freetime, goout, Dalc, Walc, health, failures,
alcohol_total, parent_edu, support_total, school, sex,
address, famsize, Pstatus, schoolsup, famsup, paid,
activities, nursery, higher, internet, romantic, has_failed,
Mjob, Fjob, reason, guardian

## Important Notes

- G1 and G2 must NOT be used as model inputs.
- G3 is the prediction target, not an input.
- Do not include pass_fail, risk_level, risk_code, or target.
- Derived features must follow Student 2 preprocessing rules.
- Categorical encodings must match the original pipeline.
- Raw form answers cannot be passed directly without preparation.

## Inference

Use inference.py and its predict_grade() function.
Input must be a pandas DataFrame containing all 34 expected columns.

## Validation

Both deployment pipelines passed the smoke test:
- Math: 34 inputs -> 47 processed features -> prediction successful.
- Portuguese: 34 inputs -> 47 processed features -> prediction successful.
- Feature order matched training.
- No missing processed values.

## Limitations

The test R2 values are relatively low. Predictions are estimates,
not guaranteed student grades.

Feature importance indicates model reliance, not causation.

The raw web-form-to-feature transformation must be verified
against the original Student 2 preprocessing implementation.

## Software Versions

See metadata/software_versions.json.
