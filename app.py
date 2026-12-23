
import streamlit as st
import pandas as pd
import joblib
import re
import numpy as np
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="HireShield | Job Scam Detector",
    page_icon="🛡️",
    layout="wide"
)

# -------------------------------
# CUSTOM LIGHT THEME
# -------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #faf9ff !important;
}

/* Header */
[data-testid="stHeader"] {
    background-color: #faf9ff !important;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Global text colour */
.stApp {
    color: #252525 !important;
}

.stApp p,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6,
.stApp label,
.stApp li,
.stApp strong,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] *,
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] *,
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] * {
    color: #252525 !important;
}

/* Hero section */
.hero {
    background-color: #eeeaff !important;
    padding: 28px;
    border-radius: 15px;
    border: 1px solid #ded7f5;
}

.hero h1,
.hero h3,
.hero p {
    color: #252525 !important;
}

/* Text input fields */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background-color: #ffffff !important;
    color: #252525 !important;
    -webkit-text-fill-color: #252525 !important;
    border: 1px solid #d6d2e5 !important;
    border-radius: 8px !important;
}

/* Input placeholder */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder,
input::placeholder,
textarea::placeholder {
    color: #777777 !important;
    -webkit-text-fill-color: #777777 !important;
    opacity: 1 !important;
}

/* Input focus */
.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: #a99ae8 !important;
    box-shadow: 0 0 0 1px #a99ae8 !important;
}

/* Buttons */
.stButton > button {
    background-color: #e8e2ff !important;
    color: #252525 !important;
    border: 1px solid #cfc5f5 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

.stButton > button p,
.stButton > button span {
    color: #252525 !important;
    -webkit-text-fill-color: #252525 !important;
}

.stButton > button:hover {
    background-color: #dcd3ff !important;
    border-color: #b9adf5 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border: 1px solid #e0dced !important;
    padding: 18px !important;
    border-radius: 12px !important;
}

[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #252525 !important;
}

/* Checkboxes */
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p,
[data-testid="stCheckbox"] label span {
    color: #252525 !important;
}

/* Checkbox accent */
[data-testid="stCheckbox"] input {
    accent-color: #a99ae8 !important;
}

/* Existing Streamlit alerts: light background and dark text */
[data-testid="stAlert"] {
    background-color: #f1eff8 !important;
    border: 1px solid #ded9eb !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    color: #252525 !important;
    -webkit-text-fill-color: #252525 !important;
}

/* Custom notification boxes */
.hs-notice {
    background-color: #f1eff8 !important;
    border: 1px solid #ded9eb !important;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 12px 0;
    color: #252525 !important;
    font-size: 15px;
    line-height: 1.6;
}

.hs-notice p,
.hs-notice span,
.hs-notice strong {
    color: #252525 !important;
    -webkit-text-fill-color: #252525 !important;
}

/* Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #dedbea !important;
    border-radius: 12px !important;
}

/* Progress bar */
[data-testid="stProgressBar"] {
    background-color: #e9e5f5 !important;
}

[data-testid="stProgressBar"] > div {
    background-color: #e9e5f5 !important;
}

[data-testid="stProgressBar"] > div > div > div {
    background-color: #aa9be8 !important;
}

/* Dropdowns */
[data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] div,
[data-testid="stMultiSelect"] div {
    color: #252525 !important;
}

/* Dropdown menus */
[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="select"] {
    background-color: #ffffff !important;
    color: #252525 !important;
}

/* Dividers */
hr {
    border-color: #e2deed !important;
}

/* Footer and captions */
[data-testid="stCaptionContainer"] {
    color: #444444 !important;
}

/* Remove unwanted dark backgrounds */
[data-testid="stVerticalBlock"] {
    background-color: transparent;
}

</style>
""", unsafe_allow_html=True)


# -------------------------------
# CUSTOM LIGHT NOTIFICATION BOX
# -------------------------------

def show_notice(message):
    st.markdown(
        f"""
        <div class="hs-notice">
            {message}
        </div>
        """,
        unsafe_allow_html=True
    )


# -------------------------------
# LOAD SAVED MODEL COMPONENTS
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "hireshield_model.pkl")
tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
encoder = joblib.load(MODEL_DIR / "onehot_encoder.pkl")
threshold = joblib.load(MODEL_DIR / "threshold.pkl")


# -------------------------------
# HEADER
# -------------------------------

st.markdown("""
<div class="hero">
    <h1>🛡️ HireShield</h1>
    <h3>AI-Powered Job & Internship Scam Risk Detector</h3>
    <p>
        Analyse job postings, identify potential fraud signals
        and make more informed application decisions.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()


# -------------------------------
# JOB POSTING INPUT
# -------------------------------

st.header("🔍 Analyse a Job Posting")

job_description = st.text_area(
    "Paste the complete job posting:",
    height=250,
    placeholder="Paste job title, company details, description, requirements and benefits..."
)

st.subheader("Additional Job Details")

col1, col2 = st.columns(2)

with col1:
    location = st.text_input("Location")
    department = st.text_input("Department")
    salary_range = st.text_input("Salary Range")
    employment_type = st.text_input("Employment Type")

with col2:
    required_experience = st.text_input("Required Experience")
    required_education = st.text_input("Required Education")
    industry = st.text_input("Industry")
    function = st.text_input("Job Function")


# -------------------------------
# OTHER INFORMATION
# -------------------------------

st.subheader("Other Information")

col3, col4, col5 = st.columns(3)

with col3:
    telecommuting = st.checkbox("Remote / Telecommuting")

with col4:
    has_company_logo = st.checkbox("Company Logo Available")

with col5:
    has_questions = st.checkbox("Screening Questions Available")


# -------------------------------
# PREDICTION
# -------------------------------

if st.button("🔍 Analyse Job Posting", type="primary"):

    if not job_description.strip():
        show_notice("Please paste a job description first.")

    else:

        # Prepare text
        combined_text = re.sub(
            r"\s+",
            " ",
            job_description.lower()
        ).strip()

        # Prepare categorical features
        categorical_columns = [
            "location",
            "department",
            "salary_range",
            "employment_type",
            "required_experience",
            "required_education",
            "industry",
            "function"
        ]

        input_data = pd.DataFrame([{
            "location": location.strip() or "Unknown",
            "department": department.strip() or "Unknown",
            "salary_range": salary_range.strip() or "Unknown",
            "employment_type": employment_type.strip() or "Unknown",
            "required_experience": required_experience.strip() or "Unknown",
            "required_education": required_education.strip() or "Unknown",
            "industry": industry.strip() or "Unknown",
            "function": function.strip() or "Unknown"
        }])

        # Transform text
        text_features = tfidf.transform([combined_text])

        # Transform categorical features
        categorical_features = encoder.transform(
            input_data[categorical_columns]
        )

        # Prepare binary features
        binary_features = csr_matrix([[
            int(telecommuting),
            int(has_company_logo),
            int(has_questions)
        ]])

        # Combine all features
        final_features = hstack([
            text_features,
            categorical_features,
            binary_features
        ]).tocsr()

        # Predict fraud score
        fraud_probability = model.predict_proba(
            final_features
        )[0][1]

        # -------------------------------
        # RISK CLASSIFICATION
        # -------------------------------

        if fraud_probability < 0.30:
            risk_level = "LOW"
            risk_description = "Fewer fraud-associated signals detected."

        elif fraud_probability < 0.60:
            risk_level = "MEDIUM"
            risk_description = "Some fraud-associated signals detected. Review carefully."

        else:
            risk_level = "HIGH"
            risk_description = "Several fraud-associated signals detected. Proceed cautiously."

        # -------------------------------
        # RESULT DISPLAY
        # -------------------------------

        st.divider()
        st.header("📊 Analysis Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Estimated Fraud Risk",
                f"{fraud_probability * 100:.2f}%"
            )

        with result_col2:
            st.metric(
                "Risk Category",
                risk_level
            )

        # Light risk classification notification
        show_notice(
            f"<strong>{risk_level} RISK:</strong> {risk_description}"
        )

        # Existing model threshold decision
        if fraud_probability >= threshold:
            show_notice(
                "<strong>⚠️ Potential Fraud Risk Detected</strong><br>"
                "This job posting has indicators associated with fraudulent postings."
            )
        else:
            show_notice(
                "<strong>Lower Fraud Risk Detected</strong><br>"
                "The model found fewer indicators associated with fraudulent postings."
            )

        # -------------------------------
        # MODEL EXPLANATION
        # -------------------------------

        feature_names = (
            list(tfidf.get_feature_names_out())
            + list(encoder.get_feature_names_out(categorical_columns))
            + [
                "Telecommuting",
                "Company Logo",
                "Screening Questions"
            ]
        )

        contributions = (
            final_features.toarray().ravel()
            * model.coef_.ravel()
        )

        st.divider()
        st.header("🔎 Signals Influencing This Result")

        st.write(
            "These features contributed most strongly "
            "to the model's prediction."
        )

        # Increasing risk
        with st.container(border=True):

            st.subheader("🟠 Signals Increasing Fraud Risk")

            positive_indices = np.argsort(contributions)[::-1]
            positive_count = 0

            for index in positive_indices:

                if contributions[index] > 0:

                    value = contributions[index]

                    st.write(f"**{feature_names[index]}**")

                    st.progress(
                        min(abs(value) / 2, 1.0)
                    )

                    st.caption(
                        f"Contribution: +{value:.4f} log-odds"
                    )

                    positive_count += 1

                if positive_count == 5:
                    break

            if positive_count == 0:
                st.write("No positive feature contributions found.")

        # Reducing risk
        with st.container(border=True):

            st.subheader("🟢 Signals Reducing Fraud Risk")

            negative_indices = np.argsort(contributions)
            negative_count = 0

            for index in negative_indices:

                if contributions[index] < 0:

                    value = abs(contributions[index])

                    st.write(f"**{feature_names[index]}**")

                    st.progress(
                        min(value / 2, 1.0)
                    )

                    st.caption(
                        f"Contribution: -{value:.4f} log-odds"
                    )

                    negative_count += 1

                if negative_count == 5:
                    break

            if negative_count == 0:
                st.write("No negative feature contributions found.")

        # -------------------------------
        # DISCLAIMER
        # -------------------------------

        st.caption(
            "Feature contributions explain the influence of individual "
            "features on the Logistic Regression model's log-odds. "
            "They are not percentages or proof of fraud."
        )

        st.caption(
            "Risk categories are illustrative score bands, not validated "
            "real-world fraud probabilities."
        )

        show_notice(
            "<strong>Safety Reminder:</strong> Always verify the employer "
            "independently before sharing personal information or accepting a job offer."
        )


# -------------------------------
# JOB SAFETY CHECKLIST
# -------------------------------

st.divider()

st.header("✅ Job Safety Checklist")

st.write(
    "Before applying or accepting an offer, independently verify these details:"
)

with st.container(border=True):

    check1 = st.checkbox(
        "I have checked the company's official website."
    )

    check2 = st.checkbox(
        "I have verified the recruiter's identity and official email address."
    )

    check3 = st.checkbox(
        "I have checked whether the job is listed on the company's careers page."
    )

    check4 = st.checkbox(
        "I have confirmed that no payment or registration fee is being requested."
    )

    check5 = st.checkbox(
        "I have reviewed the job responsibilities, salary and employment terms."
    )

    completed_checks = sum([
        check1, check2, check3, check4, check5
    ])

    st.progress(completed_checks / 5)

    st.caption(
        f"{completed_checks} out of 5 safety checks completed."
    )


# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "🛡️ HireShield | AI-Based Job & Internship Scam Risk Detector"
)

st.caption(
    "Model trained on historical job posting data (2012–2014). "
    "Modern scam patterns may differ from the training data."
)
