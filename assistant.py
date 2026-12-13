import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSISTANT_DIR = os.path.join(BASE_DIR, "models", "smart_assistant")
MODEL_DIR = os.path.join(ASSISTANT_DIR, "flan_t5_small")

with open(os.path.join(ASSISTANT_DIR, "project_knowledge.json"), "r", encoding="utf-8") as f:
    PROJECT_KNOWLEDGE = json.load(f)

with open(os.path.join(ASSISTANT_DIR, "project_faq.json"), "r", encoding="utf-8") as f:
    PROJECT_FAQ = json.load(f)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
ai_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(DEVICE)
ai_model.eval()


def detect_topics(question):
    q = question.lower()
    detected = []

    topic_keywords = {
        "classification": [
            "classification", "classify", "classifier",
            "risk", "high risk", "medium risk", "low risk"
        ],
        "regression": [
            "regression", "grade", "g3",
            "final mark", "predict grade"
        ],
        "clustering": [
            "cluster", "clustering", "k-means",
            "k2", "k4", "behaviour", "behavior"
        ],
        "evaluation": [
            "evaluation", "evaluate", "metric", "metrics",
            "accuracy", "precision", "recall", "macro f1",
            "rmse", "mae", "r2", "ari", "silhouette"
        ],
        "overview": [
            "project", "dataset", "data mining", "overview", "objective"
        ]
    }

    for topic, words in topic_keywords.items():
        if any(word in q for word in words):
            detected.append(topic)

    return detected


def answer_question(question):
    if not isinstance(question, str) or not question.strip():
        return {
            "answer": "Please enter a question.",
            "source": "Input validation",
            "topic": None,
            "topics": []
        }

    q = question.lower()
    topics = detect_topics(question)

    # Specific test accuracy questions
    if "accuracy" in q and any(w in q for w in ["highest", "best", "all four", "values", "test"]):
        if "highest" in q or "best" in q:
            return {
                "answer": (
                    "**Highest classification test accuracy:**\n"
                    "- Subject: Math\n"
                    "- Setting: with_G1G2\n"
                    "- Model: Random Forest\n"
                    "- Test Accuracy: 0.886076 (88.61%)"
                ),
                "source": "Verified Project Results: final_test_results.csv",
                "topic": "classification",
                "topics": ["classification"]
            }
        return {
            "answer": (
                "**Classification Test Accuracy Results:**\n"
                "- **Math — no_G1G2:** Logistic Regression — 0.455696 (45.57%)\n"
                "- **Math — with_G1G2:** Random Forest — 0.886076 (88.61%)\n"
                "- **Portuguese — no_G1G2:** Random Forest — 0.592308 (59.23%)\n"
                "- **Portuguese — with_G1G2:** Random Forest — 0.838462 (83.85%)"
            ),
            "source": "Verified Project Results: final_test_results.csv",
            "topic": "classification",
            "topics": ["classification"]
        }

    # Metrics questions
    metric_words = [
        "metric", "metrics", "evaluate", "evaluation",
        "accuracy", "precision", "recall", "f1",
        "rmse", "mae", "r2", "ari", "silhouette"
    ]
    if any(word in q for word in metric_words):
        requested = []
        if any(w in q for w in ["classification", "classifier", "classify", "risk"]):
            requested.append("classification")
        if any(w in q for w in ["regression", "regressor", "grade", "g3"]):
            requested.append("regression")
        if any(w in q for w in ["clustering", "cluster", "k-means", "k2", "k4"]):
            requested.append("clustering")

        if not requested:
            requested = ["classification", "regression", "clustering"]

        metric_answers = {
            "classification": (
                "**Classification metrics:**\n"
                "- **Accuracy:** Overall proportion of correct predictions.\n"
                "- **Precision:** How many predicted cases in a class are correct.\n"
                "- **Recall:** How many actual cases in a class are correctly identified.\n"
                "- **Macro F1:** Average F1-score across the three risk classes, giving each class equal weight."
            ),
            "regression": (
                "**Regression metrics:**\n"
                "- **MAE:** Mean Absolute Error; average absolute difference between predicted and actual grades.\n"
                "- **RMSE:** Root Mean Squared Error; penalizes larger prediction errors more strongly.\n"
                "- **R²:** Indicates how much of the variation in actual grades is explained by the model."
            ),
            "clustering": (
                "**Clustering metrics:**\n"
                "- **Silhouette Score:** Measures how well-separated and cohesive the discovered clusters are.\n"
                "- **Bootstrap ARI:** Measures the consistency of clustering assignments across bootstrap samples."
            )
        }

        return {
            "answer": "\n\n".join(metric_answers[t] for t in requested),
            "source": "Verified Project Knowledge Base",
            "topic": requested[0] if len(requested) == 1 else "multiple",
            "topics": requested
        }

    # K2 vs K4 comparison
    if "clustering" in topics and any(w in q for w in ["difference", "compare", "which is better", "k2 vs k4", "k2 and k4", "more stable"]):
        return {
            "answer": (
                "The project supports two clustering solutions: K2 and K4. "
                "K2 divides students into two broader behaviour groups and is more stable, "
                "with a bootstrap ARI of 0.836. K4 divides students into four more detailed "
                "behaviour groups, but its stability is lower, with a bootstrap ARI of 0.472. "
                "Therefore, K2 is more reliable in terms of clustering stability, while K4 "
                "provides more detailed student behaviour profiles."
            ),
            "source": "Verified Project Knowledge Base",
            "topic": "clustering",
            "topics": ["clustering"]
        }

    # Multi-topic or single-topic FAQ
    content_topics = [t for t in topics if t in PROJECT_FAQ and t != "evaluation"]
    if len(content_topics) > 1:
        parts = [f"**{t.title()}:**\n{PROJECT_FAQ[t]}" for t in content_topics]
        return {
            "answer": "\n\n".join(parts),
            "source": "Verified Project Knowledge Base",
            "topic": "multiple",
            "topics": content_topics
        }

    if content_topics:
        topic = content_topics[0]
        return {
            "answer": PROJECT_FAQ[topic],
            "source": "Verified Project Knowledge Base",
            "topic": topic,
            "topics": [topic]
        }

    return {
        "answer": (
            "I could not identify a verified answer for this question. "
            "Please ask about classification, regression, clustering, "
            "evaluation metrics, or the project objective."
        ),
        "source": "Knowledge boundary",
        "topic": None,
        "topics": []
    }
