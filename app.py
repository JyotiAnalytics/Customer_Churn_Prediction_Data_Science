import os
import joblib
import pandas as pd
import streamlit as st

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# 2. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "final_churn_pipeline.pkl"
)

SAMPLE_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "X_features.csv"
)

# =====================================================
# 3. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    pipeline = joblib.load(MODEL_PATH)

    return pipeline


# =====================================================
# 4. LOAD SAMPLE DATA
# =====================================================

@st.cache_data
def load_sample_data():

    if os.path.exists(SAMPLE_PATH):

        sample = pd.read_csv(SAMPLE_PATH)

        sample = sample.loc[
            :,
            ~sample.columns.str.contains("^Unnamed")
        ]

        return sample

    return None


# =====================================================
# 5. APPLICATION HEADER
# =====================================================

st.title("📊 Customer Churn Prediction System")

st.markdown(
    """
    ### Predict Customer Churn Using Machine Learning

    Upload customer data to predict whether customers
    are likely to leave the company.

    **Model:** Tuned Machine Learning Model
    """
)

st.divider()

# =====================================================
# 6. SIDEBAR
# =====================================================

st.sidebar.title("About Project")

st.sidebar.info(
    """
    Customer Churn Prediction

    Machine Learning Project

    Dataset:
    IBM Telco Customer Churn

    Models:
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - XGBoost
    - SVM
    - KNN

    Final Model:
    Selected using F1 Score
    """
)

# =====================================================
# 7. LOAD PIPELINE
# =====================================================

try:

    pipeline = load_model()

    model = pipeline["model"]

    preprocessor = pipeline["preprocessor"]

    st.success(
        f"Model Loaded Successfully: {pipeline['model_name']}"
    )

except Exception as error:

    st.error(f"Model Loading Error: {error}")

    st.stop()


# =====================================================
# 8. SAMPLE DATA DOWNLOAD
# =====================================================

st.subheader("📁 Upload Customer Dataset")

sample_data = load_sample_data()

if sample_data is not None:

    st.download_button(
        label="Download Sample CSV",
        data=sample_data.to_csv(index=False),
        file_name="sample_customer_data.csv",
        mime="text/csv"
    )

    st.caption(
        "Use this sample to understand the required input columns."
    )

else:

    st.warning(
        "Sample X_features.csv file was not found."
    )


# =====================================================
# 9. FILE UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Upload Customer CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        input_data = pd.read_csv(uploaded_file)

        input_data = input_data.loc[
            :,
            ~input_data.columns.str.contains("^Unnamed")
        ]

        st.subheader("Uploaded Dataset")

        st.dataframe(
            input_data.head(),
            use_container_width=True
        )

        st.write(
            "Dataset Shape:",
            input_data.shape
        )

        # =============================================
        # 10. VALIDATE INPUT COLUMNS
        # =============================================

        expected_columns = list(
            preprocessor.feature_names_in_
        )

        missing_columns = [
            col for col in expected_columns
            if col not in input_data.columns
        ]

        extra_columns = [
            col for col in input_data.columns
            if col not in expected_columns
        ]

        if missing_columns:

            st.error(
                f"Missing Required Columns: {missing_columns}"
            )

            st.stop()

        if extra_columns:

            st.warning(
                f"Extra Columns Will Be Ignored: {extra_columns}"
            )

        # Keep the exact training feature order.
        input_data = input_data[expected_columns]

        # =============================================
        # 11. PREDICTION
        # =============================================

        if st.button(
            "🚀 Predict Customer Churn",
            use_container_width=True
        ):

            processed_data = preprocessor.transform(
                input_data
            )

            predictions = model.predict(
                processed_data
            )

            # =========================================
            # 12. PREDICTION PROBABILITY
            # =========================================

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    processed_data
                )

                classes = list(model.classes_)

                if 1 in classes:
                    positive_index = classes.index(1)
                elif "Yes" in classes:
                    positive_index = classes.index("Yes")
                else:
                    positive_index = None

                if positive_index is not None:

                    churn_probability = (
                        probabilities[:, positive_index] * 100
                    )

                else:

                    churn_probability = [None] * len(predictions)

            else:

                churn_probability = [None] * len(predictions)

            # =========================================
            # 13. CREATE RESULT DATAFRAME
            # =========================================

            result = input_data.copy()

            result["Predicted_Churn"] = [
                "Yes" if str(value) in ["1", "Yes"] else "No"
                for value in predictions
            ]

            result["Churn_Probability"] = churn_probability

            # =========================================
            # 14. DISPLAY RESULTS
            # =========================================

            st.subheader("📈 Prediction Results")

            total_customers = len(result)

            churn_customers = (
                result["Predicted_Churn"] == "Yes"
            ).sum()

            non_churn_customers = (
                result["Predicted_Churn"] == "No"
            ).sum()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Customers",
                total_customers
            )

            col2.metric(
                "Predicted Churn",
                churn_customers
            )

            col3.metric(
                "Predicted Non-Churn",
                non_churn_customers
            )

            st.dataframe(
                result,
                use_container_width=True
            )

            # =========================================
            # 15. CHURN DISTRIBUTION
            # =========================================

            st.subheader("Customer Churn Distribution")

            churn_counts = (
                result["Predicted_Churn"]
                .value_counts()
            )

            st.bar_chart(churn_counts)

            # =========================================
            # 16. DOWNLOAD RESULTS
            # =========================================

            csv_data = result.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="⬇️ Download Prediction Results",
                data=csv_data,
                file_name="customer_churn_predictions.csv",
                mime="text/csv"
            )

            st.success(
                "Customer Churn Prediction Completed Successfully!"
            )

    except Exception as error:

        st.error(
            f"Prediction Error: {error}"
        )


# =====================================================
# 17. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <center>
    Customer Churn Prediction System |
    Machine Learning Project
    </center>
    """,
    unsafe_allow_html=True
)