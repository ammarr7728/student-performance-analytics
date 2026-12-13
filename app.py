import os
import sys
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import backend

# --------------------------------------------------
# CUSTOM STYLE
# --------------------------------------------------
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
st.sidebar.title("🎓 Student Analytics")
st.sidebar.caption("Academic Performance & Risk Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Student Prediction",
        "Smart Data Mining Assistant",
        "About the Models"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Data Mining Project | 2026")

# --------------------------------------------------
# PAGE 1: DASHBOARD
# --------------------------------------------------
if page == "Dashboard":
    st.title("🎓 Student Performance Analytics")
    st.subheader("Academic Performance & Risk Analysis")

    st.write(
        "An intelligent analytics platform that uses Machine Learning to analyze "
        "student performance, predict academic risk, estimate final grades, "
        "and discover student behaviour groups."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Classification Models", "4")
    with col2:
        st.metric("Regression Models", "2")
    with col3:
        st.metric("Clustering Solutions", "2")

    st.divider()
    st.subheader("Platform Capabilities")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### 📊 Risk Classification
        Predicts the student's academic risk:
        - High Risk
        - Medium Risk
        - Low Risk

        Supports Math and Portuguese (with or without G1/G2).
        """)

        st.markdown("""
        ### 🎯 Grade Prediction
        Estimates the student's final grade (G3) using tuned Random Forest regression models.
        """)

    with col2:
        st.markdown("""
        ### 👥 Behaviour Clustering
        Discovers student behaviour patterns using K-Means clustering:
        - Four-group solution (K4)
        - Two-group solution (K2)
        """)

        st.markdown("""
        ### 🤖 Smart Data Mining Assistant
        Interactive assistant grounded in the project's verified knowledge base and evaluation results.
        """)

    st.info("Select a page from the sidebar to analyze a student or ask questions about the models.")

# --------------------------------------------------
# PAGE 2: STUDENT PREDICTION
# --------------------------------------------------
elif page == "Student Prediction":
    st.title("📋 Student Analysis")
    st.write("Enter the student's information below.")

    with st.form("student_form"):
        st.subheader("1. Academic Information")
        col1, col2, col3 = st.columns(3)

        with col1:
            subject = st.selectbox("Subject", ["math", "portuguese"], format_func=lambda x: x.title())
            age = st.number_input("Age", min_value=15, max_value=22, value=18)
            studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4], index=1)

        with col2:
            failures = st.selectbox("Past Class Failures", [0, 1, 2, 3], index=0)
            absences = st.number_input("Number of Absences", min_value=0, max_value=100, value=0)
            traveltime = st.selectbox("Travel Time", [1, 2, 3, 4], index=0)

        with col3:
            use_grades = st.checkbox("Include G1 and G2 grades", value=False)
            G1 = st.number_input("First Period Grade (G1)", min_value=0, max_value=20, value=10, disabled=not use_grades)
            G2 = st.number_input("Second Period Grade (G2)", min_value=0, max_value=20, value=10, disabled=not use_grades)

        st.divider()
        st.subheader("2. Personal Information")
        col1, col2, col3 = st.columns(3)

        with col1:
            school = st.selectbox("School", ["GP", "MS"])
            sex = st.selectbox("Sex", ["F", "M"])
            address = st.selectbox("Address Type", ["U", "R"])
            famsize = st.selectbox("Family Size", ["GT3", "LE3"])
            Pstatus = st.selectbox("Parent Cohabitation", ["T", "A"])

        with col2:
            Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4], index=2)
            Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4], index=2)
            Mjob = st.selectbox("Mother's Job", ["at_home", "health", "other", "services", "teacher"])
            Fjob = st.selectbox("Father's Job", ["at_home", "health", "other", "services", "teacher"])
            guardian = st.selectbox("Guardian", ["mother", "father", "other"])

        with col3:
            reason = st.selectbox("Reason for Choosing School", ["course", "home", "other", "reputation"])
            famrel = st.selectbox("Family Relationship", [1, 2, 3, 4, 5], index=3)
            freetime = st.selectbox("Free Time", [1, 2, 3, 4, 5], index=2)
            goout = st.selectbox("Going Out", [1, 2, 3, 4, 5], index=2)

        st.divider()
        st.subheader("3. Lifestyle and Support")
        col1, col2, col3 = st.columns(3)

        with col1:
            Dalc = st.selectbox("Workday Alcohol Consumption", [1, 2, 3, 4, 5], index=0)
            Walc = st.selectbox("Weekend Alcohol Consumption", [1, 2, 3, 4, 5], index=0)
            health = st.selectbox("Health Status", [1, 2, 3, 4, 5], index=2)

        with col2:
            schoolsup = st.selectbox("School Support", ["yes", "no"])
            famsup = st.selectbox("Family Support", ["yes", "no"])
            paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
            activities = st.selectbox("Extracurricular Activities", ["yes", "no"])

        with col3:
            nursery = st.selectbox("Attended Nursery", ["yes", "no"])
            higher = st.selectbox("Wants Higher Education", ["yes", "no"])
            internet = st.selectbox("Internet Access", ["yes", "no"])
            romantic = st.selectbox("Romantic Relationship", ["yes", "no"])

        st.divider()
        cluster_mode = st.selectbox(
            "Clustering Method",
            ["k2", "k4"],
            format_func=lambda x: "Two Groups (K2)" if x == "k2" else "Four Groups (K4)"
        )

        submitted = st.form_submit_button("🚀 Analyze Student", use_container_width=True)

    if submitted:
        student_data = pd.DataFrame([{
            "school": school, "sex": sex, "age": age, "address": address,
            "famsize": famsize, "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu,
            "Mjob": Mjob, "Fjob": Fjob, "reason": reason, "guardian": guardian,
            "traveltime": traveltime, "studytime": studytime, "failures": failures,
            "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
            "activities": activities, "nursery": nursery, "higher": higher,
            "internet": internet, "romantic": romantic, "famrel": famrel,
            "freetime": freetime, "goout": goout, "Dalc": Dalc, "Walc": Walc,
            "health": health, "absences": absences
        }])

        if use_grades:
            student_data["G1"] = G1
            student_data["G2"] = G2

        st.divider()
        st.header("📈 Analysis Results")

        try:
            with st.spinner("Analyzing student data..."):
                risk = backend.predict_risk(student_data, subject=subject, use_grades=use_grades)
                grade = backend.predict_grade(student_data, subject=subject)
                cluster = backend.predict_student_cluster(student_data, mode=cluster_mode)

            st.success("Analysis completed successfully!")

            st.subheader("Academic Risk")
            st.metric("Predicted Risk Level", risk["risk_label"])

            probability_df = pd.DataFrame({
                "Risk Level": list(risk["probabilities"].keys()),
                "Probability (%)": [v * 100 for v in risk["probabilities"].values()]
            })
            st.bar_chart(probability_df.set_index("Risk Level"))

            st.divider()
            st.subheader("Predicted Final Grade")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Predicted G3", f"{grade['predicted_G3']:.2f} / 20")
            with col2:
                st.metric("Pass Prediction", "Pass" if grade["pass_prediction"] else "Fail")

            st.divider()
            st.subheader("Student Behaviour Group")
            st.metric("Assigned Cluster", f"Cluster {cluster['cluster']}")
            st.write(f"**Behaviour Description:** {cluster['cluster_description']}")
            st.write(f"**Border Margin:** {cluster['border_margin']:.3f}")

            if cluster["outside_training_range"]:
                st.warning("Some student values are outside the training data range.")

            st.info(cluster["note"])
            st.caption("Predictions are estimates produced by machine learning models and should not be treated as definitive academic decisions.")

        except Exception as error:
            st.error("An error occurred during prediction.")
            st.exception(error)

# --------------------------------------------------
# PAGE 3: SMART DATA MINING ASSISTANT
# --------------------------------------------------
elif page == "Smart Data Mining Assistant":
    st.title("🤖 Smart Data Mining Assistant")
    st.write(
        "Ask questions about the Student Academic Performance & Risk Analysis project. "
        "The assistant uses the project's verified knowledge base."
    )

    @st.cache_resource
    def load_project_assistant():
        import assistant
        return assistant

    try:
        assistant_module = load_project_assistant()

        if "assistant_messages" not in st.session_state:
            st.session_state.assistant_messages = [
                {
                    "role": "assistant",
                    "content": "Hello! Ask me about classification, regression, clustering, or model evaluation."
                }
            ]

        for message in st.session_state.assistant_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask about your Data Mining project...")

        if question:
            st.session_state.assistant_messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing your question..."):
                    result = assistant_module.answer_question(question)
                    answer = result["answer"]
                    st.markdown(answer)
                    st.caption(
                        f"Topic: {', '.join(result.get('topics', [])) or 'General'} "
                        f"| Source: {result.get('source', 'Project Assistant')}"
                    )

            st.session_state.assistant_messages.append({"role": "assistant", "content": answer})

    except Exception as e:
        st.error(f"Could not load the Smart Assistant: {e}")
        st.info("Please check that assistant.py and the saved assistant model folder exist.")

# --------------------------------------------------
# PAGE 4: ABOUT THE MODELS
# --------------------------------------------------
elif page == "About the Models":
    st.title("🤖 About the Machine Learning Models")

    st.subheader("Classification")
    st.write("Four trained classification models predict academic risk for Math and Portuguese, with or without G1/G2.")

    st.subheader("Regression")
    st.write("Two tuned Random Forest regression models estimate the final grade (G3) for Math and Portuguese.")

    st.subheader("Clustering")
    st.write("K-Means clustering discovers student behaviour groups using academic, social, and lifestyle features.")

    st.warning(
        "The four-cluster solution is moderately stable, while the two-cluster solution is more stable. "
        "Cluster descriptions are approximate behaviour patterns."
    )

    st.subheader("Project Information")
    st.write("""
    **Project:** Student Academic Performance & Risk Analysis  
    **Course:** Data Mining (AIE323)  
    **Models:** Classification, Regression, K-Means Clustering  
    **Data:** Student performance datasets (Math and Portuguese)
    """)
