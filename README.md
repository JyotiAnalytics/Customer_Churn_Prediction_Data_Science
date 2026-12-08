# 🚀 Customer Churn Prediction | End-to-End Data Science Project

<h3 align="center">
  📊 Customer Churn Analysis | Machine Learning | SQL | Python | Streamlit
</h3>

<p align="center">
  An End-to-End Data Science Project to Analyze Customer Behavior,
  Predict Customer Churn, and Generate Business Insights.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/SQL-Server-red?style=for-the-badge&logo=microsoftsqlserver&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge" />
</p>

---

## 📌 Project Overview

Customer Churn Prediction is an end-to-end Data Science and Machine Learning project focused on identifying customers who are likely to leave a telecommunications service provider.

Customer churn is one of the major challenges faced by businesses. Losing customers can affect revenue, profitability, and long-term business growth.

This project uses the **IBM Telco Customer Churn Dataset** to understand customer behavior, analyze churn patterns, identify important factors influencing customer decisions, and build predictive Machine Learning models.

The project covers the complete Data Science workflow, starting from data collection and preprocessing to model development, evaluation, SQL analysis, and deployment using Streamlit.

### 🎯 Main Goal

To develop a Machine Learning solution that helps businesses:

- Identify customers who are likely to churn.
- Understand customer behavior and subscription patterns.
- Discover important factors associated with customer churn.
- Analyze revenue and customer segments.
- Support data-driven customer retention strategies.

---

## 📊 Dataset Information

**Dataset Name:** IBM Telco Customer Churn Dataset

**Total Records:** 7,043 Customers

**Problem Type:** Binary Classification

**Target Variable:** `Churn`

| Target Value | Description |
|---|---|
| Yes | Customer left the company |
| No | Customer stayed with the company |

### Dataset Features

| Feature | Description |
|---|---|
| customerID | Unique customer identifier |
| gender | Customer gender |
| SeniorCitizen | Senior citizen status |
| Partner | Partner status |
| Dependents | Dependent status |
| tenure | Number of months with the company |
| PhoneService | Phone service subscription |
| MultipleLines | Multiple line subscription |
| InternetService | Internet service type |
| OnlineSecurity | Online security subscription |
| OnlineBackup | Online backup subscription |
| DeviceProtection | Device protection subscription |
| TechSupport | Technical support subscription |
| StreamingTV | Streaming TV subscription |
| StreamingMovies | Streaming movies subscription |
| Contract | Customer contract type |
| PaperlessBilling | Paperless billing status |
| PaymentMethod | Payment method |
| MonthlyCharges | Monthly customer charges |
| TotalCharges | Total customer charges |
| Churn | Customer churn status |

---

## 🛠️ Technologies & Tools

### Programming Language
- Python

### Data Analysis & Manipulation
- NumPy
- Pandas

### Data Visualization
- Matplotlib
- Seaborn

### Machine Learning
- Scikit-learn
- XGBoost

### Database & SQL
- Microsoft SQL Server
- SQL Server Management Studio (SSMS)

### Deployment
- Streamlit

### Model Saving
- Joblib

### Development Tools
- Jupyter Notebook
- Visual Studio Code
- Git
- GitHub

---

## 🔍 Complete Data Science Workflow

### 01. Data Collection

- Import the IBM Telco Customer Churn dataset.
- Load the dataset using Pandas.
- Understand dataset dimensions and structure.
- Identify numerical and categorical features.

### 02. Data Cleaning

- Check missing values.
- Identify duplicate records.
- Handle inconsistent data.
- Convert columns into appropriate data types.
- Prepare a clean dataset for analysis.

### 03. Exploratory Data Analysis (EDA)

Performed detailed Exploratory Data Analysis to understand customer behavior.

**Univariate Analysis**
- Customer distribution.
- Numerical feature distributions.
- Categorical feature analysis.
- Churn distribution.

**Bivariate Analysis**
- Churn vs Gender.
- Churn vs Contract.
- Churn vs Internet Service.
- Churn vs Payment Method.
- Churn vs Tenure.
- Churn vs Monthly Charges.

**Multivariate Analysis**
- Feature relationships.
- Correlation analysis.
- Customer behavior patterns.
- Churn-related feature analysis.

### 04. Statistical Analysis

- Descriptive Statistics.
- Correlation Analysis.
- Hypothesis Testing.
- Statistical Significance Testing.
- Distribution Analysis.

### 05. Feature Engineering

- Feature Creation.
- Categorical Feature Encoding.
- Numerical Feature Transformation.
- Feature Preparation.

### 06. Data Preprocessing

- Missing Value Imputation.
- One-Hot Encoding.
- Feature Scaling.
- ColumnTransformer.
- Pipeline Creation.
- Train-Test Split.

### 07. Machine Learning Model Development

Implemented multiple classification algorithms.

| Model | Algorithm |
|---|---|
| 1 | Logistic Regression |
| 2 | Decision Tree Classifier |
| 3 | Random Forest Classifier |
| 4 | XGBoost Classifier |
| 5 | Support Vector Machine |
| 6 | K-Nearest Neighbors |

### 08. Model Evaluation

Evaluated the models using:

- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- Confusion Matrix
- Classification Report
- Cross-Validation

### 09. Hyperparameter Tuning

Applied hyperparameter optimization techniques:

- GridSearchCV
- RandomizedSearchCV
- Stratified Cross-Validation

### 10. Final Model Selection

Compared the performance of multiple Machine Learning algorithms and selected the tuned Random Forest model for the Streamlit application.

**Selected Model:** Tuned Random Forest Classifier

### 11. Model Saving

- Saved the trained Machine Learning model.
- Used Joblib for model persistence.
- Loaded the saved model for future predictions.

### 12. SQL Data Analysis

Performed business-oriented analysis using Microsoft SQL Server.

**SQL Analysis Includes:**

- Basic Customer Analysis
- Customer Churn Analysis
- Churn Rate Calculation
- Revenue Analysis
- Monthly Charges Analysis
- Contract-Based Analysis
- Internet Service Analysis
- Payment Method Analysis
- Customer Segmentation
- Business Insights

### 13. Streamlit Deployment

Developed an interactive web application using Streamlit.

Application features:

- Load the trained Machine Learning model.
- Upload customer CSV files.
- Generate customer churn predictions.
- Display total customer count.
- Display predicted churn customers.
- Display predicted non-churn customers.
- Download prediction results as CSV.

---

## 🌐 Streamlit Web Application

The project includes an interactive Streamlit application that allows users to upload customer data and generate churn predictions.

### Application Highlights

| Feature | Description |
|---|---|
| Model Loading | Loads the trained Tuned Random Forest model |
| CSV Upload | Upload customer datasets |
| Churn Prediction | Predict customer churn status |
| Customer Summary | Display prediction statistics |
| Result Export | Download prediction results as CSV |

The application supports prediction for customer records provided through an uploaded CSV file.

---

## 📁 Project Structure

```text
Customer_Churn_Prediction_Data_Science/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── outputs/
│   ├── reports/
│   └── visualizations/
│
├── sql/
│   ├── 01_Basic_and_Churn_Analysis.sql
│   └── 02_Revenue_and_Customer_Segmentation.sql
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

---

## ⚙️ Installation & Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/JyotiAnalytics/Customer_Churn_Prediction_Data_Science.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Customer_Churn_Prediction_Data_Science
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### Step 7: Open the Application

Open your browser and visit:

```text
http://localhost:8501
```

---

## 💡 Business Insights & Applications

Customer churn prediction can help businesses understand customer retention challenges.

Potential business applications include:

- Identifying customers with a high predicted churn risk.
- Understanding customer subscription behavior.
- Analyzing contract and payment patterns.
- Identifying customer segments requiring attention.
- Supporting customer retention planning.
- Improving data-driven business decisions.

**Note:** Machine Learning predictions indicate estimated churn risk, not guaranteed customer behavior.

---

## 🚀 Future Enhancements

Some possible improvements for this project:

- Deploy the application on Streamlit Cloud.
- Integrate real-time customer data.
- Add interactive business dashboards.
- Improve model performance through additional experimentation.
- Add model explainability using SHAP.
- Develop automated customer retention recommendations.
- Integrate a database for prediction history.

---

## 👨‍💻 About the Author

### Jyoti Ranjan Bhanja

**Aspiring Data Scientist | Python | SQL | Machine Learning | Data Analysis**

I am interested in Data Science, Data Analytics, Machine Learning, and solving real-world business problems using data.

This project demonstrates my practical learning and implementation of an end-to-end Data Science workflow.

### Connect With Me

- GitHub: [JyotiAnalytics](https://github.com/JyotiAnalytics)

---

## ⭐ Support

If you find this project useful or informative, please consider giving this repository a ⭐ Star.

Your support and feedback are appreciated!

---

<p align="center">
  <b>THANK YOU FOR VISITING MY PROJECT!</b>
</p>

<p align="center">
  Made with ❤️ using Python, SQL & Machine Learning.
</p>
