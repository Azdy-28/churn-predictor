import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.joblib")
    with open("metrics.json", "r") as f:
        metrics = json.load(f)
    return model, metrics


model, metrics = load_artifacts()

st.title("Customer Churn Prediction & Risk Dashboard")
st.caption(f"Active Model: **{metrics['best_model']}** | Dataset Size: **{metrics['dataset_rows']}** customers")

tab1, tab2 = st.tabs(["Live Predictor", "Model Comparison & Insights"])

with tab1:
    st.subheader("Enter Customer Account Details")
    col1, col2 = st.columns(2)

    with col1:
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
        monthly_charges = st.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=1.0)
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=float(tenure * monthly_charges),
            step=10.0,
        )

    with col2:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    if st.button("Predict Churn Risk", type="primary"):
        input_df = pd.DataFrame(
            [
                {
                    "tenure": tenure,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                    "Contract": contract,
                    "InternetService": internet,
                    "TechSupport": tech_support,
                    "PaymentMethod": payment,
                }
            ]
        )

        prob = float(model.predict_proba(input_df)[0][1])
        percent = prob * 100

        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Churn Probability", f"{percent:.1f}%")

        if percent >= 60:
            m2.error("Risk Level: HIGH — Immediate retention offer recommended.")
        elif percent >= 30:
            m2.warning("Risk Level: MEDIUM — Monitor account engagement.")
        else:
            m2.success("Risk Level: LOW — Customer likely to stay.")

with tab2:
    st.subheader("Benchmark Across 3 Classifiers")
    rows = []
    for name, vals in metrics["results"].items():
        rows.append(
            {
                "Model": name,
                "ROC-AUC": vals["ROC-AUC"],
                "F1-Score": vals["F1-Score"],
                "Precision": vals["Precision"],
                "Recall": vals["Recall"],
                "Accuracy": vals["Accuracy"],
            }
        )
    st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

    st.subheader("Top 10 Features Driving Churn")
    feat_df = pd.DataFrame(
        list(metrics["top_features"].items()), columns=["Feature", "Importance"]
    ).set_index("Feature")
    st.bar_chart(feat_df)

    st.subheader(f"Confusion Matrix ({metrics['best_model']})")
    cm = metrics["results"][metrics["best_model"]]["Confusion_Matrix"]
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: Stayed", "Actual: Churned"],
        columns=["Predicted: Stayed", "Predicted: Churned"],
    )
    st.table(cm_df)