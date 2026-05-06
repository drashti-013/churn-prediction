import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import streamlit as st
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# PAGE CONFIGURATION
# Must be the first Streamlit command in the script
# Sets browser tab title, icon, and layout
# ============================================================
st.set_page_config(
    page_title="Churn Prediction System",
    page_icon="🔮",
    layout="wide"
)

# ============================================================
# LOAD SAVED MODEL AND ARTIFACTS
# @st.cache_resource: Loads model only once
# Prevents reloading on every user interaction
# ============================================================
@st.cache_resource
def load_model():
    # Load the best trained model (XGBoost based on CV)
    with open('model/churn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    # Load label encoders for binary columns
    with open('model/encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    # Load feature names to maintain correct column order
    with open('model/feature_names.pkl', 'rb') as f:
        features = pickle.load(f)
    # Load model comparison results for Model Info page
    with open('model/result.pkl', 'rb') as f:
        results = pickle.load(f)
    return model, encoders, features, results

model, encoders, feature_names, results = load_model()

# ============================================================
# SIDEBAR NAVIGATION
# Allows user to switch between pages
# ============================================================
with st.sidebar:
    st.title("Churn Predictor")
    st.markdown("---")
    page = st.radio(
        "Select Page",
        ["Home", "Predict", "Model Info"]
    )
    st.markdown("---")

# ============================================================
# PAGE 1: HOME
# Overview of the project and how it works
# ============================================================
if page == 'Home':
    st.title('Customer Churn Prediction System')
    st.subheader("Machine Learning Insights with SHAP Explainability")
    st.markdown("---")

    # 3 info cards showing objective, methodology, industry use
    col1, col2, col3 = st.columns(3)
    with col1:
        st.success(
            "### Objective\n"
            "Predict whether a customer "
            "will leave or stay!"
        )
    with col2:
        st.info(
            "### Methodology\n"
            "ML Model + SHAP Explanation "
            "for each prediction."
        )
    with col3:
        st.warning(
            "### Industry Use\n"
            "Jio, Airtel, Banks use this "
            "to retain customers!"
        )

    st.markdown("---")
    st.subheader("How it Works?")
    st.markdown("""
    1. **Enter customer details**
    2. **Click the Predict button**
    3. **View Churn Probability (%)**
    4. **Understand reasons using SHAP graph**
    5. **Follow business recommendations**
    """)

# ============================================================
# PAGE 2: PREDICT
# Main prediction page with input form and results
# ============================================================
elif page == "Predict":
    st.title("Customer Churn Prediction")
    st.write("Please enter customer details below.")
    st.markdown("---")

    # 3 columns for organized input layout
    col1, col2, col3 = st.columns(3, gap="large")

    # ── Column 1: Personal Information ──────────────────────
    with col1:
        st.markdown("### Personal Info")
        st.markdown("---")

        # SeniorCitizen: already 0/1 in dataset
        # Converted to Yes/No for user-friendliness
        senior     = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner    = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])

        # Tenure: how many months customer has been with company
        tenure     = st.slider("Tenure (months)", 0, 72, 12)

    # ── Column 2: Services ──────────────────────────────────
    with col2:
        st.markdown("### Services")
        st.markdown("---")

        # MultipleLines and StreamingTV removed
        # Low SHAP impact - not useful for prediction
        phone      = st.selectbox("Phone Service", ["Yes", "No"])
        internet   = st.selectbox(
                        "Internet Service",
                        ["Fiber optic", "DSL", "No"]
                    )
        security   = st.selectbox(
                        "Online Security",
                        ["No", "Yes", "No internet service"]
                    )
        backup     = st.selectbox(
                        "Online Backup",
                        ["Yes", "No", "No internet service"]
                    )
        protection = st.selectbox(
                        "Device Protection",
                        ["No", "Yes", "No internet service"]
                    )
        tech       = st.selectbox(
                        "Tech Support",
                        ["No", "Yes", "No internet service"]
                    )
        movies     = st.selectbox(
                        "Streaming Movies",
                        ["No", "Yes", "No internet service"]
                    )

    # ── Column 3: Contract and Payment ──────────────────────
    with col3:
        st.markdown("### Contract & Payment")
        st.markdown("---")

        # PaperlessBilling removed - low business impact
        contract = st.selectbox(
                    "Contract Type",
                    ["Month-to-month", "One year", "Two year"]
                   )
        payment  = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check",
                     "Bank transfer (automatic)",
                     "Credit card (automatic)"]
                   )
        monthly  = st.number_input(
                    "Monthly Charges",
                    0.0, 200.0, 65.0
                   )
        total    = st.number_input(
                    "Total Charges",
                    0.0, 10000.0, 1500.0
                   )

    st.markdown("---")

    # ── Predict Button ───────────────────────────────────────
    if st.button("Predict", use_container_width=True):

        # ── STEP 1: Create Input Dictionary ─────────────────
        # All raw user inputs collected into a dictionary
        # SeniorCitizen converted to 0/1 directly
        input_data = {
            'SeniorCitizen'   : 1 if senior == "Yes" else 0,
            'Partner'         : partner,
            'Dependents'      : dependents,
            'tenure'          : tenure,
            'PhoneService'    : phone,
            'OnlineSecurity'  : security,
            'OnlineBackup'    : backup,
            'DeviceProtection': protection,
            'TechSupport'     : tech,
            'StreamingMovies' : movies,
            'MonthlyCharges'  : monthly,
            'TotalCharges'    : total,
            'InternetService' : internet,
            'Contract'        : contract,
            'PaymentMethod'   : payment,
        }

        # ============================================================
        # VALIDATIONS
        # ============================================================

        validation_errors = []

        # No internet service validations
        if internet == "No":

            internet_features = [
                security,
                backup,
                protection,
                tech,
                movies
            ]

            invalid_services = any(
                service != "No internet service"
                for service in internet_features
            )

            if invalid_services:
                validation_errors.append(
                    "If Internet Service is 'No', "
                    "all internet-related services must be "
                    "'No internet service'."
                )

        # Phone service validation
        if phone == "No":
            if internet == "Fiber optic":
                validation_errors.append(
                    "Fiber optic internet usually requires "
                    "phone service."
                )

        # Total charges basic validation
        expected_total = monthly * tenure

        if tenure > 0 and total < (expected_total * 0.3):
            validation_errors.append(
                "Total Charges seem too low compared "
                "to Monthly Charges and Tenure."
            )

        # Show validation errors
        if validation_errors:

            for error in validation_errors:
                st.error(error)

            st.stop()

        # ── STEP 2: Convert to DataFrame ─────────────────────
        # Model expects DataFrame as input
        input_df = pd.DataFrame([input_data])

        # ── STEP 3: Add tenure_group Feature ─────────────────
        # Feature engineered in train_model.py
        # Must be recreated here for prediction
        def get_tenure_group(t):
            if t <= 12:   return 'New'
            elif t <= 24: return 'Regular'
            elif t <= 48: return 'Loyal'
            else:         return 'Champion'

        input_df['tenure_group'] = get_tenure_group(tenure)

        # ── STEP 4: Binary Encoding ───────────────────────────
        # Apply saved LabelEncoders on binary columns
        # Same encoders used during training
        binary_cols = [
            'Partner', 'Dependents', 'PhoneService',
            'OnlineSecurity', 'OnlineBackup',
            'DeviceProtection', 'TechSupport',
            'StreamingMovies'
        ]
        for col in binary_cols:
            if col in encoders:
                input_df[col] = encoders[col].transform(
                    input_df[col].astype(str)
                )

        # ── STEP 5: OneHot Encoding ───────────────────────────
        # pd.get_dummies() for multi-category columns
        # Same method used in train_model.py
        multi_cols = [
            'InternetService',
            'Contract',
            'PaymentMethod',
            'tenure_group'
        ]
        input_df = pd.get_dummies(
            input_df,
            columns=multi_cols,
            drop_first=False,
            dtype=int
        )

        # ── STEP 6: Feature Alignment ─────────────────────────
        # Ensure columns match exactly with training data
        # reindex: adds missing columns with 0
        # Removes extra columns not seen during training
        input_df = input_df.reindex(
            columns=feature_names,
            fill_value=0
        )

        # ── STEP 7: Make Prediction ───────────────────────────
        # predict_proba returns probability for each class
        # [0][1] = probability of Churn = Yes
        prob = model.predict_proba(input_df)[0][1]

        # ── STEP 8: Determine Risk Level ──────────────────────
        # 3 levels based on probability threshold
        if prob < 0.30:
            risk  = "LOW RISK"
            emoji = "🟢"
        elif prob < 0.70:
            risk  = "MEDIUM RISK"
            emoji = "🟡"
        else:
            risk  = "HIGH RISK"
            emoji = "🔴"

        # ── STEP 9: Display Result ────────────────────────────
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            # st.metric shows value with label
            st.metric(
                "Churn Probability",
                f"{prob*100:.1f}%"
            )
            if prob >= 0.70:
                st.error(
                    f"{emoji} {risk} - "
                    "Customer is likely to churn!"
                )
            elif prob >= 0.30:
                st.warning(
                    f"{emoji} {risk} - "
                    "Monitor customer closely."
                )
            else:
                st.success(
                    f"{emoji} {risk} - "
                    "Customer is likely to stay."
                )

        with col2:
            st.subheader("Risk Level")
            # Progress bar shows probability visually
            st.progress(int(prob * 100))
            st.write(f"**{emoji} {prob*100:.1f}% - {risk}**")

        # ── STEP 10: SHAP Explanation ─────────────────────────
        # Explains WHY the model made this prediction
        # TreeExplainer works best with XGBoost/RandomForest
        # LinearExplainer used as fallback for LogisticRegression
        st.markdown("---")
        st.subheader("Why will customer churn?")

        with st.spinner("Calculating SHAP values..."):
            import shap
            from sklearn.linear_model import LogisticRegression

            # Choose explainer based on model type
            if isinstance(model, LogisticRegression):
                explainer   = shap.LinearExplainer(
                                model, input_df)
                shap_values = explainer.shap_values(input_df)
            else:
                # XGBoost or Random Forest
                explainer   = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(input_df)


            # Extract top 3 features driving churn
            # Sort by absolute SHAP value (highest impact first)
            feature_impacts = list(zip(
                feature_names, shap_values[0]
            ))
            feature_impacts.sort(
                key=lambda x: abs(x[1]), reverse=True
            )
            top3 = feature_impacts[:3]

            # Map technical feature names to human-readable text
            # OneHot columns have different names after encoding
            reason_map = {
                'Contract_Month-to-month'       : 'Month-to-Month Contract',
                'Contract_One year'             : 'One Year Contract',
                'Contract_Two year'             : 'Two Year Contract',
                'MonthlyCharges'                : 'High Monthly Charges',
                'tenure'                        : 'Short Tenure (New Customer)',
                'TechSupport_No'                : 'No Tech Support',
                'TechSupport_Yes'               : 'Has Tech Support',
                'InternetService_Fiber optic'   : 'Fiber Optic Internet',
                'InternetService_DSL'           : 'DSL Internet',
                'InternetService_No'            : 'No Internet Service',
                'OnlineBackup_No'               : 'No Online Backup',
                'OnlineSecurity_No'             : 'No Online Security',
                'PaymentMethod_Electronic check': 'Electronic Check Payment',
                'tenure_group_New'              : 'New Customer (< 1 year)',
                'tenure_group_Regular'          : 'Regular Customer',
                'TotalCharges'                  : 'Total Charges',
            }

            # Build explanation text from top 3 features
            reasons = []
            for feat, val in top3:
                if val > 0 and feat in reason_map:
                    reasons.append(reason_map[feat])

            if reasons:
                st.warning(
                    "🤖 AI Insight: Customer likely to churn due to: "
                    + ", ".join(reasons)
                )
            else:
                st.success(
                    "🤖 AI Insight: Customer appears stable "
                    "with low churn risk."
                )

        # ── STEP 11: Recommendation Engine ───────────────────
        # Business action suggestions based on customer profile
        # Each condition maps to a specific business intervention
        st.markdown("---")
        st.subheader("Recommendations")

        recs = []

        # High monthly charges = offer discount
        if monthly > 70:
            recs.append({
                "problem": "High Monthly Charges",
                "action" : "Offer a 20% discount",
                "impact" : "Reduces churn risk by ~15%"
            })

        # New customer = needs onboarding support
        if tenure < 12:
            recs.append({
                "problem": "New Customer",
                "action" : "Launch onboarding campaign",
                "impact" : "Increases retention by ~20%"
            })

        # Month-to-month = push to annual plan
        if contract == "Month-to-month":
            recs.append({
                "problem": "Short-Term Contract",
                "action" : "Promote yearly plan (1 month free)",
                "impact" : "Reduces churn risk by ~30%"
            })

        # No tech support = trial offer
        if tech == "No":
            recs.append({
                "problem": "No Tech Support",
                "action" : "Offer free Tech Support trial",
                "impact" : "Improves satisfaction by ~25%"
            })

        # No security = free add-on
        if security == "No":
            recs.append({
                "problem": "No Online Security",
                "action" : "Offer free Security add-on",
                "impact" : "Increases engagement by ~18%"
            })

        # Display recommendations in 3 columns
        # Red = Problem, Yellow = Action, Green = Impact
        if recs:
            for r in recs:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.error(f"⚠️ {r['problem']}")
                with c2:
                    st.warning(f"💡 {r['action']}")
                with c3:
                    st.success(f"📈 {r['impact']}")
        else:
            st.success(
                "Happy Customer! "
                "Consider offering loyalty rewards."
            )

# ============================================================
# PAGE 3: MODEL INFO
# Shows model comparison table and performance charts
# ============================================================
elif page == "Model Info":
    st.title("Model Comparison")
    st.markdown("---")

    # Convert results dictionary to DataFrame for display
    st.subheader("Model Performance Overview")
    results_df = pd.DataFrame(results).T
    st.dataframe(results_df, use_container_width=True)

    st.markdown("---")

    # Bar charts for key metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Recall (Primary)")
        # Recall is most important - missed churn = revenue loss
        recall_data = {
            m: v['Recall']
            for m, v in results.items()
        }
        st.bar_chart(recall_data)

    with col2:
        st.subheader("F1 Score")
        # F1 = balance between precision and recall
        f1_data = {
            m: v['F1 Score']
            for m, v in results.items()
        }
        st.bar_chart(f1_data)

    with col3:
        st.subheader("AUC Score")
        # AUC = overall model performance (1 = perfect)
        auc_data = {
            m: v['AUC']
            for m, v in results.items()
        }
        st.bar_chart(auc_data)

    st.markdown("---")

    # Project methodology summary
    st.info("""
    **Model Insights:**
    - **Recall is prioritized** — Missed churn = Revenue Loss!
    - **SMOTE** applied to handle class imbalance (26% churn)
    - **Encoding** done after train/test split to prevent data leakage
    - **SHAP** used for model explainability
    - **Feature Selection** based on correlation analysis + SHAP
    - **Cross Validation** used for reliable model selection
    - **Dataset:** Telco Customer Churn (Kaggle)
    """)