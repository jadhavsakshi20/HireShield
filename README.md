# 🛡️ HireShield – AI-Powered Job & Internship Scam Detector

**An ML-powered web application that analyzes job and internship postings to identify patterns associated with fraudulent recruitment and help job seekers make safer decisions.**

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.11-blue?logo=python](https://img.shields.io/badge/Python-3.11-blue?logo=python)" />
&#x20; \<img src="[https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit)" />
&#x20; \<img src="[https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Deployed-success](https://img.shields.io/badge/Status-Deployed-success)" />
\</p>

---

## 1. Project Overview

HireShield is a machine learning project designed to help job seekers identify potentially fraudulent job and internship postings.

The application analyzes job descriptions and other recruitment-related information using a trained Logistic Regression model. It generates an estimated fraud risk score, categorizes the result into a risk level, and displays signals that influenced the prediction.

The project combines data preprocessing, exploratory data analysis, machine learning, model evaluation, and an interactive Streamlit application.

**Live Application:** [Add your Streamlit app URL here]

**GitHub Repository:** [https://github.com/jadhavsakshi20/HireShield](https://github.com/jadhavsakshi20/HireShield)

---

## 2. Problem Statement

Online job platforms have made job searching more accessible, but fraudulent recruitment postings remain a concern.

Fake job advertisements may use misleading company information, unrealistic opportunities, suspicious descriptions, or requests for money and personal information.

Job seekers, especially students and fresh graduates, may find it difficult to distinguish legitimate opportunities from potentially fraudulent ones.

HireShield addresses this problem by using machine learning to identify patterns associated with fraudulent job postings and provide an additional layer of awareness during the job search process.

---

## 3. Project Objectives

1. **Analyze Job Postings:** Understand the characteristics and patterns of genuine and fraudulent recruitment advertisements.
2. **Clean and Preprocess Data:** Handle missing values, prepare text data, and transform categorical features.
3. **Build a Classification Model:** Train a machine learning model to distinguish between genuine and fraudulent job postings.
4. **Evaluate Model Performance:** Measure precision, recall, F1-score, and accuracy.
5. **Develop an Interactive Application:** Allow users to submit job details and receive an estimated fraud risk assessment.
6. **Provide Explainability:** Display signals that contribute to increasing or reducing the model's fraud-risk score.

---

## 4. Dataset Description

**Dataset:** Fake Job Postings Dataset (EMSCAD)

The dataset contains job advertisements with information about company profiles, job descriptions, requirements, benefits, and other recruitment-related attributes.

| Dataset Information     |  Value |
| ----------------------- | -----: |
| Total Records           | 17,880 |
| Total Original Columns  |     18 |
| Genuine Job Postings    | 17,014 |
| Fraudulent Job Postings |    866 |
| Genuine Postings        | 95.16% |
| Fraudulent Postings     |  4.84% |

### Selected Features

The model uses a combination of text, categorical, and binary features.

| Feature Type | Features                                                                                                             |
| ------------ | -------------------------------------------------------------------------------------------------------------------- |
| Text         | Combined job title, company profile, description, requirements, and benefits                                         |
| Categorical  | Location, department, salary range, employment type, required experience, required education, industry, and function |
| Binary       | Telecommuting, company logo availability, and application questions                                                  |

**Target Variable:**

- `0` – Genuine job posting
- `1` – Fraudulent job posting

The original CSV dataset is not included in this repository. The trained model files are included, so the deployed application does not need the original dataset at runtime.

---

## 5. Technology Stack

| Technology          | Purpose                                     |
| ------------------- | ------------------------------------------- |
| Python              | Core programming language                   |
| Pandas              | Data manipulation and preprocessing         |
| NumPy               | Numerical operations                        |
| Scikit-learn        | Machine learning and feature extraction     |
| TF-IDF              | Text feature extraction                     |
| Logistic Regression | Fraud classification                        |
| Random Forest       | Model comparison                            |
| RandomOverSampler   | Handling class imbalance during training    |
| SciPy               | Sparse feature matrix operations            |
| MySQL               | Database exploration and SQL practice       |
| Streamlit           | Interactive web application                 |
| Joblib              | Saving and loading trained model components |

---

## 6. Project Workflow

The project follows an end-to-end machine learning workflow.

### Step 1: Data Understanding and Exploration

- Inspected dataset dimensions, column types, and distributions.
- Analyzed genuine and fraudulent job posting counts.
- Examined missing values and duplicate records.
- Explored text and categorical features.

### Step 2: Data Cleaning and Preprocessing

- Handled missing text values.
- Replaced missing categorical values with `Unknown`.
- Created a combined text feature using relevant job information.
- Prepared categorical and binary features for model training.

### Step 3: Feature Engineering

**Text Feature Extraction**

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert job posting text into numerical features.

Configuration:

- N-gram range: `(1, 2)`
- Maximum features: `30,000`
- Minimum document frequency: `2`
- Sublinear TF: Enabled

**Categorical Encoding**

One-Hot Encoding was used to transform categorical variables into numerical representations.

### Step 4: Model Training

Two classification algorithms were compared:

1. Logistic Regression
2. Random Forest Classifier

Due to the imbalance between genuine and fraudulent postings, RandomOverSampler was applied to the training data only.

A group-based train, validation, and test split was used to reduce the risk of identical job descriptions appearing across different datasets.

### Step 5: Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Logistic Regression was selected for the final application based on its overall performance and ability to identify fraudulent postings.

### Step 6: Application Development

The trained model components were integrated into a Streamlit application.

Users can enter job information, submit it for analysis, and view the estimated fraud risk score, risk category, and contributing signals.

---

## 7. Model Performance

The final Logistic Regression model was evaluated on an untouched test dataset.

### Final Test Results

| Evaluation Metric |  Score |
| ----------------- | -----: |
| Accuracy          | 96.08% |
| Precision         | 65.46% |
| Recall            | 85.41% |
| F1-Score          | 74.12% |

### Confusion Matrix

| Actual / Predicted | Genuine | Fraudulent |
| ------------------ | ------: | ---------: |
| Genuine            |   3,211 |        105 |
| Fraudulent         |      34 |        199 |

**Key Observations**

- The model correctly identified 199 fraudulent postings out of 233 in the test dataset.
- Fraud recall of 85.41% indicates that the model detected a large proportion of fraudulent postings.
- Precision of 65.46% indicates that some genuine postings were also flagged as potentially fraudulent.
- The model uses a classification threshold of `0.30` to prioritize detecting fraudulent postings.

---

## 8. How HireShield Works

The application processes the submitted job information through the saved preprocessing components and trained classification model.

### Application Workflow

```mermaid
flowchart TD
    A[User Opens HireShield] --> B[Enter Job Posting Details]
    B --> C[Text and Feature Preprocessing]
    C --> D[TF-IDF Vectorization]
    C --> E[Categorical Encoding]
    C --> F[Binary Feature Processing]
    D --> G[Combine Feature Matrices]
    E --> G
    F --> G
    G --> H[Logistic Regression Model]
    H --> I[Fraud Risk Score]
    I --> J[Risk Category]
    J --> K[Explainable Signals]
    K --> L[Job Safety Checklist]
```

### Risk Categories

The application displays the model's estimated fraud risk and assigns a corresponding risk category.

The result is intended as an initial screening indicator, not a definitive judgment about an employer or job posting.

### Explainable Results

HireShield displays signals that contribute to the prediction:

- **Signals Increasing Fraud Risk:** Features associated with a higher model score.
- **Signals Reducing Fraud Risk:** Features associated with a lower model score.

These explanations are based on Logistic Regression feature contributions and help users understand which inputs influenced the result.

---

## 9. Application Features

### 1. Job Posting Analysis

Users can enter job descriptions and relevant recruitment details for analysis.

### 2. Estimated Fraud Risk

Displays an estimated risk score based on the trained machine learning model.

### 3. Risk Classification

Provides an easy-to-understand risk category.

### 4. Explainable Predictions

Displays signals that increase or reduce the model's estimated fraud risk.

### 5. Job Safety Checklist

Provides a manual checklist to encourage users to verify important recruitment details, such as:

- Official company website
- Recruiter email authenticity
- Job availability on the official careers page
- Requests for registration fees or payments
- Clarity of job responsibilities and requirements

The checklist is a manual verification aid and does not affect the machine learning prediction.

---

## 10. Project Structure

```text
HireShield/
│
├── app.py
│
├── models/
│   ├── hireshield_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── onehot_encoder.pkl
│   └── threshold.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_data_preprocessing.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 11. Getting Started

### Prerequisites

- Python 3.11 or higher
- Git
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/jadhavsakshi20/HireShield.git
```

### Step 2: Navigate to the Project Directory

```bash
cd HireShield
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

**Windows PowerShell:**

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 12. Deployment

HireShield is deployed using **Streamlit Community Cloud**.

The application can be accessed through its public deployment URL without requiring users to install Python or the project dependencies locally.

The trained model components are loaded from the repository's `models/` directory.

**Live Demo:** [Add your Streamlit app URL here]

---

## 13. Limitations

- **Historical Dataset:** The dataset contains job postings from 2012–2014. Modern recruitment scams may have different patterns.
- **False Positives:** Some genuine job postings may be flagged as potentially fraudulent.
- **False Negatives:** Some fraudulent postings may not be detected.
- **Model Generalization:** Performance on the historical test dataset does not guarantee the same performance on current job advertisements.
- **Risk Score Interpretation:** The displayed score is a model-generated estimate and should not be interpreted as a calibrated real-world probability.
- **Independent Verification:** The application does not independently verify company registrations, recruiter identities, or live job listings.

**Important:** HireShield is an educational machine learning project and a preliminary screening tool. A low-risk result does not guarantee that a job is genuine, and a high-risk result does not prove that a job is fraudulent. Always verify opportunities through official company channels.

---

## 14. Future Improvements

- Integrate company and recruiter verification through trusted sources.
- Add URL and domain reputation analysis.
- Expand the training dataset with newer job postings.
- Explore additional machine learning models and improved model calibration.
- Improve explainability with more detailed feature-level insights.
- Add job posting history and comparison features.
- Develop more comprehensive reporting and analytics.

---

## 15. Author

**Sakshi Jadhav**

B.E. – Artificial Intelligence and Data Science

Interested in Data Analytics, Machine Learning, and Data-Driven Applications.

---

## 16. License

This project is intended for educational and portfolio purposes.

first&#x20;
