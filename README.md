# Student Performance Analytics & Risk Analysis

## 1. Project Overview

Student Performance Analytics is a Data Mining project designed to analyze
students' academic performance and behavioural patterns.

The system combines three main Data Mining techniques:

- **Classification:** Predicts student academic risk levels.
- **Regression:** Estimates students' final grades (G3).
- **Clustering:** Discovers groups of students with similar behavioural patterns.

The project also provides an interactive Streamlit web application with
student prediction, What-If Analysis, and a Smart Data Mining Assistant.

## 2. Main Features

### Student Prediction
Users can enter student information and obtain:

- Predicted academic risk: High, Medium, or Low.
- Risk-class probabilities.
- Estimated final grade (G3).
- Pass/fail prediction based on the project's pass mark.
- Behavioural cluster assignment.

### What-If Analysis
Users can select a student and modify selected behavioural or academic
features, including:

- Study time
- Absences
- Previous failures
- Going out
- Workday alcohol consumption
- Weekend alcohol consumption

The application compares the baseline predictions with the modified
scenario predictions.

**Important:** What-If results represent changes in model predictions.
They do not establish causal relationships.

### Smart Data Mining Assistant
The assistant answers questions about:

- Project objectives and techniques.
- Classification and regression.
- Model evaluation metrics.
- Actual classification and regression results.
- K2 and K4 clustering.

It uses verified project information and a local FLAN-T5 model.

### Clustering Analysis
The system supports two behavioural clustering configurations:

- **K2:** Two broader behavioural groups.
- **K4:** Four more detailed behavioural groups.

The clustering results are exploratory behavioural patterns, not
confirmed labels or diagnoses of individual students.

## 3. Data Mining Models

### Classification

Four trained classification models are integrated:

| Subject | Grade Features | Model | Test Accuracy |
|---|---|---|---:|
| Math | Without G1/G2 | Logistic Regression | 45.57% |
| Math | With G1/G2 | Random Forest | 88.61% |
| Portuguese | Without G1/G2 | Random Forest | 59.23% |
| Portuguese | With G1/G2 | Random Forest | 83.85% |

The models predict three risk categories: High, Medium, and Low.

### Regression

Tuned Random Forest models estimate the final grade (G3).

| Subject | MAE | RMSE | R² |
|---|---:|---:|---:|
| Math | 3.1944 | 4.1708 | 0.1109 |
| Portuguese | 2.3085 | 3.3860 | 0.0679 |

These values are the final reported test evaluation results.

### Clustering

The clustering component explores student behavioural patterns.

The reported bootstrap stability results are:

| Configuration | Bootstrap ARI |
|---|---:|
| K2 | 0.836 |
| K4 | 0.472 |

K2 showed higher stability in the reported analysis, while K4 provides
more detailed behavioural groups.

## 4. Project Structure

```text
Student_Performance_Analytics/
│
├── app.py
├── backend.py
├── assistant.py
├── requirements.txt
├── README.md
├── Student_Performance_Deployment.ipynb
│
├── data/
│   ├── Cleaned datasets
│   ├── Train/test datasets
│   ├── Preprocessors
│   └── Metadata
│
├── models/
│   ├── classification/
│   ├── regression/
│   ├── clustering/
│   └── smart_assistant/
│
├── utils/
│   ├── preprocessing.py
│   └── clustering_inference.py
│
├── assets/
│   └── clustering/
│
├── bonus_evidence/
│   ├── smart_assistant_test_results.csv
│   └── what_if_analysis_results.csv
│
└── incoming/
    └── Original team handover archives
```

The structure above describes the main project components. Some folders
may contain additional supporting files and evaluation reports.

## 5. Installation

### Requirements

- Python 3.10 or later (use a compatible environment for the saved models).
- pip
- The complete project directory, including the trained models,
  preprocessors, datasets, and assistant model files.

### Install dependencies

Open a terminal in the project root directory and run:

```bash
pip install -r requirements.txt
```

PyTorch installation may require a platform-specific installation command.
Refer to the official PyTorch installation instructions if needed.

## 6. Run the Web Application

From the project root directory, run:

```bash
streamlit run app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open the URL in a browser to access the application.

## 7. Application Pages

The application contains the following pages:

1. **Dashboard:** Project overview and available analysis features.
2. **Student Prediction:** Predicts student risk, final grade, and cluster.
3. **What-If Analysis:** Compares baseline and modified student scenarios.
4. **Smart Data Mining Assistant:** Answers questions about the project.
5. **About the Models:** Describes the integrated Data Mining models.

## 8. Evaluation and Evidence

The `bonus_evidence/` directory contains supporting result files:

- `smart_assistant_test_results.csv`
- `what_if_analysis_results.csv`

Additional evaluation reports, confusion matrices, feature importance
results, and clustering figures are stored in the corresponding model
output directories.

## 9. Important Notes and Limitations

- Predictions depend on the quality and distribution of the training data.
- Risk predictions are model estimates, not definitive academic judgments.
- Regression estimates may differ from actual final grades.
- What-If Analysis does not prove that changing one feature causes
  a particular academic outcome.
- Clustering describes approximate behavioural patterns and should
  not be interpreted as a definitive classification of a student.
- Model and preprocessing artifacts must be kept in their expected
  directory structure.
- The local Smart Data Mining Assistant model files must be available
  for the assistant's language-model functionality.

## 10. Team Project

**Project:** Student Academic Performance & Risk Analysis  
**Course:** Data Mining (AIE323)

This project integrates the work of the team members across data
preparation, classification, regression, clustering, and deployment.

---

**End of README**
