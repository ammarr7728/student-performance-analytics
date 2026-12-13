
import os
import json
import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# =========================================================
# 1. PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ASSISTANT_DIR = os.path.join(
    BASE_DIR, "models", "smart_assistant"
)

MODEL_DIR = os.path.join(
    ASSISTANT_DIR, "flan_t5_small"
)

KNOWLEDGE_PATH = os.path.join(
    ASSISTANT_DIR, "project_knowledge.json"
)

FAQ_PATH = os.path.join(
    ASSISTANT_DIR, "project_faq.json"
)


# =========================================================
# 2. LOAD PROJECT KNOWLEDGE AND FAQ
# =========================================================

with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
    PROJECT_KNOWLEDGE = json.load(f)

with open(FAQ_PATH, "r", encoding="utf-8") as f:
    PROJECT_FAQ = json.load(f)


# =========================================================
# 3. LOAD FLAN-T5 ON CPU
# =========================================================

DEVICE = torch.device("cpu")

# Optional: limit CPU threads to avoid excessive resource usage.
torch.set_num_threads(2)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

ai_model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_DIR,
    local_files_only=True
).to(DEVICE)

ai_model.eval()


# =========================================================
# 4. TOPIC DETECTION
# =========================================================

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
            "project", "dataset", "data mining",
            "overview", "objective"
        ]
    }

    for topic, words in topic_keywords.items():
        if any(word in q for word in words):
            detected.append(topic)

    return detected


# =========================================================
# 5. BUILD CONTEXT FOR FLAN-T5
# =========================================================

def build_project_context(topics=None):

    # Select relevant FAQ sections when topics are detected.
    if topics:
        relevant_faq = {
            topic: PROJECT_FAQ[topic]
            for topic in topics
            if topic in PROJECT_FAQ
        }
    else:
        relevant_faq = PROJECT_FAQ

    # Keep the full knowledge base available as context.
    context_data = {
        "FAQ": relevant_faq,
        "Project Knowledge Base": PROJECT_KNOWLEDGE
    }

    return json.dumps(
        context_data,
        ensure_ascii=False,
        indent=2,
        default=str
    )


# =========================================================
# 6. AI ANSWER GENERATION
# =========================================================

def generate_ai_answer(question, context):

    prompt = f"""
You are the AI assistant for a Student Performance Analytics
and Data Mining university project.

Use the project information below to answer the user's question.

PROJECT INFORMATION:
{context}

USER QUESTION:
{question}

INSTRUCTIONS:
1. Answer the question directly and clearly.
2. Use the provided project information as your main source.
3. Do not invent model results, accuracy values, or statistics.
4. Explain technical concepts in simple language.
5. If the information is not available, clearly say that.
6. If the question asks about multiple topics, explain each one.
7. Do not repeat the entire project information.
8. Give a useful answer rather than simply copying the FAQ.

ANSWER:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=768,
        truncation=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = ai_model.generate(
            **inputs,
            max_new_tokens=180,
            num_beams=2,
            do_sample=False,
            early_stopping=True
        )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer.strip()


# =========================================================
# 7. STANDARD RESPONSE FORMAT
# =========================================================

def make_response(answer, source, topic=None, topics=None):

    return {
        "answer": answer,
        "source": source,
        "topic": topic,
        "topics": topics or []
    }


# =========================================================
# 8. MAIN QUESTION ANSWERING FUNCTION
# =========================================================

def answer_question(question):

    if not isinstance(question, str) or not question.strip():
        return make_response(
            "Please enter a question.",
            "Input validation"
        )

    q = question.lower().strip()
    topics = detect_topics(question)

    # -----------------------------------------------------
    # A. VERIFIED CLASSIFICATION ACCURACY RESULTS
    # -----------------------------------------------------

    if "accuracy" in q and any(
        w in q for w in ["highest", "best", "all four", "values", "test"]
    ):

        if "highest" in q or "best" in q:
            return make_response(
                (
                    "**Highest classification test accuracy:**\n"
                    "- Subject: Math\n"
                    "- Setting: with_G1G2\n"
                    "- Model: Random Forest\n"
                    "- Test Accuracy: 0.886076 (88.61%)"
                ),
                "Verified Project Results: final_test_results.csv",
                "classification",
                ["classification"]
            )

        return make_response(
            (
                "**Classification Test Accuracy Results:**\n"
                "- **Math — no_G1G2:** Logistic Regression — "
                "0.455696 (45.57%)\n"
                "- **Math — with_G1G2:** Random Forest — "
                "0.886076 (88.61%)\n"
                "- **Portuguese — no_G1G2:** Random Forest — "
                "0.592308 (59.23%)\n"
                "- **Portuguese — with_G1G2:** Random Forest — "
                "0.838462 (83.85%)"
            ),
            "Verified Project Results: final_test_results.csv",
            "classification",
            ["classification"]
        )

    # -----------------------------------------------------
    # B. VERIFIED METRIC EXPLANATIONS
    # -----------------------------------------------------

    metric_words = [
        "metric", "metrics", "evaluate", "evaluation",
        "accuracy", "precision", "recall", "f1",
        "rmse", "mae", "r2", "ari", "silhouette"
    ]

    if any(word in q for word in metric_words):

        requested = []

        if any(w in q for w in [
            "classification", "classifier", "classify", "risk"
        ]):
            requested.append("classification")

        if any(w in q for w in [
            "regression", "regressor", "grade", "g3"
        ]):
            requested.append("regression")

        if any(w in q for w in [
            "clustering", "cluster", "k-means", "k2", "k4"
        ]):
            requested.append("clustering")

        if not requested:
            requested = [
                "classification",
                "regression",
                "clustering"
            ]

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

        return make_response(
            "\n\n".join(
                metric_answers[t] for t in requested
            ),
            "Verified Project Knowledge Base",
            requested[0] if len(requested) == 1 else "multiple",
            requested
        )

    # -----------------------------------------------------
    # C. VERIFIED K2 VS K4 COMPARISON
    # -----------------------------------------------------

    if (
        "clustering" in topics
        and any(w in q for w in [
            "difference", "compare", "which is better",
            "k2 vs k4", "k2 and k4", "more stable"
        ])
    ):

        return make_response(
            (
                "The project supports two clustering solutions: K2 and K4. "
                "K2 divides students into two broader behaviour groups and is more stable, "
                "with a bootstrap ARI of 0.836. K4 divides students into four more detailed "
                "behaviour groups, but its stability is lower, with a bootstrap ARI of 0.472. "
                "Therefore, K2 is more reliable in terms of clustering stability, while K4 "
                "provides more detailed student behaviour profiles."
            ),
            "Verified Project Knowledge Base",
            "clustering",
            ["clustering"]
        )

    # -----------------------------------------------------
    # D. AI ANSWERS USING FAQ AND KNOWLEDGE BASE
    # -----------------------------------------------------

    context = build_project_context(topics)

    try:
        ai_answer = generate_ai_answer(
            question,
            context
        )

        if ai_answer:
            return make_response(
                ai_answer,
                "FLAN-T5 Small + Project FAQ + Knowledge Base",
                topics[0] if len(topics) == 1 else (
                    "multiple" if topics else None
                ),
                topics
            )

    except Exception as e:

        print(f"FLAN-T5 generation error: {e}")

    # -----------------------------------------------------
    # E. FALLBACK IF AI GENERATION FAILS
    # -----------------------------------------------------

    content_topics = [
        t for t in topics
        if t in PROJECT_FAQ and t != "evaluation"
    ]

    if len(content_topics) > 1:

        parts = [
            f"**{t.title()}:**\n{PROJECT_FAQ[t]}"
            for t in content_topics
        ]

        return make_response(
            "\n\n".join(parts),
            "Verified Project Knowledge Base (Fallback)",
            "multiple",
            content_topics
        )

    if content_topics:

        topic = content_topics[0]

        return make_response(
            PROJECT_FAQ[topic],
            "Verified Project Knowledge Base (Fallback)",
            topic,
            [topic]
        )

    return make_response(
        (
            "I could not generate a reliable answer for this question. "
            "Please ask about classification, regression, clustering, "
            "evaluation metrics, or the project objective."
        ),
        "Knowledge boundary",
        None,
        topics
    )
