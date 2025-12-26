import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, roc_auc_score
)
import shap
import warnings

warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="Advanced Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📊 Advanced Customer Churn Analytics Dashboard</h1>', unsafe_allow_html=True)


# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    return df


df = load_data()

# Sidebar Navigation
st.sidebar.title("🎯 Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["📈 Exploratory Data Analysis", "🤖 Model Training & Evaluation", "🔮 Predict Churn", "📊 Model Insights (SHAP)"]
)


if page == "📈 Exploratory Data Analysis":
    st.header("📈 Comprehensive Exploratory Data Analysis")

    # Overview Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Customers", f"{len(df):,}")
    with col2:
        churn_rate = (df['Churn'] == 'Yes').sum() / len(df) * 100
        st.metric("Churn Rate", f"{churn_rate:.2f}%")
    with col3:
        st.metric("Features", len(df.columns) - 1)
    with col4:
        st.metric("Missing Values", df.isnull().sum().sum())

    st.markdown("---")

    # Data Overview
    with st.expander("📋 Dataset Overview", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("First 5 Rows")
            st.dataframe(df.head())
        with col2:
            st.subheader("Dataset Info")
            st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
            st.write(f"**Memory Usage:** {df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB")

    # Statistical Summary
    with st.expander("📊 Statistical Summary", expanded=False):
        st.dataframe(df.describe())

    # Churn Distribution
    st.subheader("🎯 Churn Distribution Analysis")
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        churn_counts = df['Churn'].value_counts()
        colors = ['#2ecc71', '#e74c3c']
        ax.pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%',
               colors=colors, startangle=90, textprops={'fontsize': 12, 'weight': 'bold'})
        ax.set_title("Churn Distribution", fontsize=16, fontweight='bold', pad=20)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        churn_counts.plot(kind='bar', ax=ax, color=colors)
        ax.set_title("Churn Count", fontsize=16, fontweight='bold')
        ax.set_xlabel("Churn Status", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.tick_params(axis='x', rotation=0)
        for i, v in enumerate(churn_counts.values):
            ax.text(i, v + 50, str(v), ha='center', fontweight='bold')
        st.pyplot(fig)

    # Numerical Features Analysis
    st.subheader("📉 Numerical Features Analysis")

    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    selected_num = st.selectbox("Select Numerical Feature", num_cols)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        df.boxplot(column=selected_num, by='Churn', ax=ax)
        ax.set_title(f"{selected_num} Distribution by Churn", fontsize=14, fontweight='bold')
        ax.set_xlabel("Churn", fontsize=12)
        ax.set_ylabel(selected_num, fontsize=12)
        plt.suptitle('')
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        for churn_status in df['Churn'].unique():
            data = df[df['Churn'] == churn_status][selected_num]
            ax.hist(data, alpha=0.6, label=churn_status, bins=30)
        ax.set_title(f"{selected_num} Histogram by Churn", fontsize=14, fontweight='bold')
        ax.set_xlabel(selected_num, fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.legend()
        st.pyplot(fig)

    # Categorical Features Analysis
    st.subheader("📊 Categorical Features Analysis")

    cat_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
                'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                'Contract', 'PaperlessBilling', 'PaymentMethod']

    selected_cat = st.selectbox("Select Categorical Feature", cat_cols)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(12, 6))
        crosstab = pd.crosstab(df[selected_cat], df['Churn'], normalize='index') * 100
        crosstab.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
        ax.set_title(f"{selected_cat} vs Churn Rate", fontsize=14, fontweight='bold')
        ax.set_xlabel(selected_cat, fontsize=12)
        ax.set_ylabel("Percentage", fontsize=12)
        ax.legend(title='Churn', labels=['No', 'Yes'])
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(12, 6))
        crosstab_count = pd.crosstab(df[selected_cat], df['Churn'])
        crosstab_count.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
        ax.set_title(f"{selected_cat} vs Churn Count", fontsize=14, fontweight='bold')
        ax.set_xlabel(selected_cat, fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.legend(title='Churn', labels=['No', 'Yes'])
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    # Correlation Analysis
    st.subheader("🔗 Correlation Analysis")

    # Encode categorical for correlation
    df_corr = df.copy()
    le_temp = LabelEncoder()
    for col in df_corr.select_dtypes(include=['object']).columns:
        if col != 'customerID':
            df_corr[col] = le_temp.fit_transform(df_corr[col])

    fig, ax = plt.subplots(figsize=(14, 10))
    corr_matrix = df_corr.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontsize=16, fontweight='bold', pad=20)
    st.pyplot(fig)

    # Advanced Visualizations
    st.subheader("🎨 Advanced Visualizations")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(12, 6))
        tenure_churn = df.groupby(['tenure', 'Churn']).size().unstack(fill_value=0)
        tenure_churn.plot(kind='area', ax=ax, color=['#2ecc71', '#e74c3c'], alpha=0.7)
        ax.set_title("Churn Distribution by Tenure", fontsize=14, fontweight='bold')
        ax.set_xlabel("Tenure (months)", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.legend(title='Churn', labels=['No', 'Yes'])
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(12, 6))
        contract_churn = df.groupby(['Contract', 'Churn']).size().unstack()
        contract_churn.plot(kind='bar', stacked=True, ax=ax, color=['#2ecc71', '#e74c3c'])
        ax.set_title("Churn by Contract Type (Stacked)", fontsize=14, fontweight='bold')
        ax.set_xlabel("Contract Type", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.legend(title='Churn', labels=['No', 'Yes'])
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    # Monthly Charges vs Total Charges
    fig, ax = plt.subplots(figsize=(12, 6))
    scatter = ax.scatter(df[df['Churn'] == 'No']['MonthlyCharges'],
                         df[df['Churn'] == 'No']['TotalCharges'],
                         alpha=0.5, label='No Churn', color='#2ecc71', s=30)
    scatter = ax.scatter(df[df['Churn'] == 'Yes']['MonthlyCharges'],
                         df[df['Churn'] == 'Yes']['TotalCharges'],
                         alpha=0.5, label='Churn', color='#e74c3c', s=30)
    ax.set_title("Monthly Charges vs Total Charges by Churn", fontsize=14, fontweight='bold')
    ax.set_xlabel("Monthly Charges", fontsize=12)
    ax.set_ylabel("Total Charges", fontsize=12)
    ax.legend()
    st.pyplot(fig)

elif page == "🤖 Model Training & Evaluation":
    st.header("🤖 Advanced Model Training & Evaluation")


    # Prepare data
    @st.cache_data
    def prepare_data():
        df_ml = df.copy()
        df_ml.drop('customerID', axis=1, inplace=True)

        # Feature Engineering
        df_ml['AvgChargePerMonth'] = df_ml['TotalCharges'] / (df_ml['tenure'] + 1)
        df_ml['TenureGroup'] = pd.cut(df_ml['tenure'], bins=[0, 12, 24, 48, 100],
                                      labels=['0-12', '13-24', '25-48', '49+'])

        X = df_ml.drop('Churn', axis=1)
        y = df_ml['Churn'].map({'Yes': 1, 'No': 0})

        le_dict = {}
        for col in X.columns:
            if X[col].dtype == 'object' or pd.api.types.is_categorical_dtype(X[col]):
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                le_dict[col] = le

        return X, y, le_dict, X.columns.tolist()


    X, y, le_dict, feature_names = prepare_data()

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model Training Section
    st.subheader("🚀 Model Configuration")

    col1, col2, col3 = st.columns(3)
    with col1:
        n_estimators = st.slider("Number of Estimators", 100, 500, 300, 50)
    with col2:
        max_depth = st.slider("Max Depth", 3, 10, 6)
    with col3:
        learning_rate = st.slider("Learning Rate", 0.01, 0.3, 0.1, 0.01)

    if st.button("🚀 Train Model", type="primary", use_container_width=True):
        with st.spinner("Training model... This may take a moment."):
            # Train model
            model = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                eval_metric='logloss',
                random_state=42,
                n_jobs=-1
            )

            model.fit(X_train, y_train)

            # Predictions
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            y_test_proba = model.predict_proba(X_test)[:, 1]

            # Store in session state
            st.session_state['model'] = model
            st.session_state['X_train'] = X_train
            st.session_state['X_test'] = X_test
            st.session_state['y_train'] = y_train
            st.session_state['y_test'] = y_test
            st.session_state['y_test_pred'] = y_test_pred
            st.session_state['y_test_proba'] = y_test_proba
            st.session_state['feature_names'] = feature_names
            st.session_state['le_dict'] = le_dict

            st.success("✅ Model trained successfully!")
            st.balloons()

    # Model Evaluation
    if 'model' in st.session_state:
        st.markdown("---")
        st.subheader("📊 Model Performance Metrics")

        model = st.session_state['model']
        y_test = st.session_state['y_test']
        y_test_pred = st.session_state['y_test_pred']
        y_test_proba = st.session_state['y_test_proba']
        y_train = st.session_state['y_train']
        X_train = st.session_state['X_train']

        # Calculate metrics
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, y_test_pred)
        precision = precision_score(y_test, y_test_pred)
        recall = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        roc_auc = roc_auc_score(y_test, y_test_proba)

        # Display metrics
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        with col1:
            st.metric("Train Accuracy", f"{train_acc:.4f}")
        with col2:
            st.metric("Test Accuracy", f"{test_acc:.4f}")
        with col3:
            st.metric("Precision", f"{precision:.4f}")
        with col4:
            st.metric("Recall", f"{recall:.4f}")
        with col5:
            st.metric("F1-Score", f"{f1:.4f}")
        with col6:
            st.metric("ROC-AUC", f"{roc_auc:.4f}")

        # Classification Report
        with st.expander("📋 Detailed Classification Report", expanded=False):
            report = classification_report(y_test, y_test_pred, output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose())

        # Confusion Matrix
        st.subheader("🎯 Confusion Matrix")
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            cm = confusion_matrix(y_test, y_test_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=['No Churn', 'Churn'],
                        yticklabels=['No Churn', 'Churn'])
            ax.set_title("Confusion Matrix", fontsize=14, fontweight='bold')
            ax.set_ylabel("Actual", fontsize=12)
            ax.set_xlabel("Predicted", fontsize=12)
            st.pyplot(fig)

        with col2:
            # Normalized Confusion Matrix
            fig, ax = plt.subplots(figsize=(8, 6))
            cm_normalized = confusion_matrix(y_test, y_test_pred, normalize='true')
            sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Oranges', ax=ax,
                        xticklabels=['No Churn', 'Churn'],
                        yticklabels=['No Churn', 'Churn'])
            ax.set_title("Normalized Confusion Matrix", fontsize=14, fontweight='bold')
            ax.set_ylabel("Actual", fontsize=12)
            ax.set_xlabel("Predicted", fontsize=12)
            st.pyplot(fig)

        # ROC Curve
        st.subheader("📈 ROC Curve & Precision-Recall Curve")
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            fpr, tpr, _ = roc_curve(y_test, y_test_proba)
            ax.plot(fpr, tpr, color='#1f77b4', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
            ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')
            ax.set_xlabel("False Positive Rate", fontsize=12)
            ax.set_ylabel("True Positive Rate", fontsize=12)
            ax.set_title("ROC Curve", fontsize=14, fontweight='bold')
            ax.legend(loc='lower right')
            ax.grid(alpha=0.3)
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(8, 6))
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_test_proba)
            pr_auc = auc(recall_curve, precision_curve)
            ax.plot(recall_curve, precision_curve, color='#e74c3c', lw=2,
                    label=f'PR curve (AUC = {pr_auc:.4f})')
            ax.set_xlabel("Recall", fontsize=12)
            ax.set_ylabel("Precision", fontsize=12)
            ax.set_title("Precision-Recall Curve", fontsize=14, fontweight='bold')
            ax.legend(loc='lower left')
            ax.grid(alpha=0.3)
            st.pyplot(fig)

        # Feature Importance
        st.subheader("🔝 Feature Importance")

        # Get feature names from X_train to ensure they match model
        actual_feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else feature_names

        # Ensure lengths match
        if len(actual_feature_names) != len(model.feature_importances_):
            # Use model's feature names if available
            if hasattr(model, 'feature_names_in_'):
                actual_feature_names = model.feature_names_in_.tolist()
            else:
                # Fallback: use indices
                actual_feature_names = [f'Feature_{i}' for i in range(len(model.feature_importances_))]

        col1, col2 = st.columns(2)

        with col1:
            # XGBoost Feature Importance
            fig, ax = plt.subplots(figsize=(10, 8))
            importance_df = pd.DataFrame({
                'feature': actual_feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(15)

            ax.barh(importance_df['feature'], importance_df['importance'], color='#3498db')
            ax.set_xlabel("Importance", fontsize=12)
            ax.set_title("Top 15 Feature Importance (XGBoost)", fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            st.pyplot(fig)

        with col2:
            # Feature Importance Table
            st.dataframe(
                importance_df.style.background_gradient(cmap='Blues', subset=['importance']),
                use_container_width=True
            )


elif page == "🔮 Predict Churn":
    st.header("🔮 Predict Customer Churn")

    if 'model' not in st.session_state:
        st.warning("⚠️ Please train the model first in the 'Model Training & Evaluation' page.")
    else:
        model = st.session_state['model']
        le_dict = st.session_state['le_dict']
        feature_names = st.session_state['feature_names']

        st.subheader("Enter Customer Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])

        with col2:
            multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

        with col3:
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox("Payment Method",
                                          ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                           "Credit card (automatic)"])
            monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 50.0, 0.1)

        total_charges = st.number_input("Total Charges", 0.0, 10000.0, 1000.0, 0.1)

        if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
            # Prepare input data
            input_data = {
                'gender': gender,
                'SeniorCitizen': senior_citizen,
                'Partner': partner,
                'Dependents': dependents,
                'tenure': tenure,
                'PhoneService': phone_service,
                'MultipleLines': multiple_lines,
                'InternetService': internet_service,
                'OnlineSecurity': online_security,
                'OnlineBackup': online_backup,
                'DeviceProtection': device_protection,
                'TechSupport': tech_support,
                'StreamingTV': streaming_tv,
                'StreamingMovies': streaming_movies,
                'Contract': contract,
                'PaperlessBilling': paperless_billing,
                'PaymentMethod': payment_method,
                'MonthlyCharges': monthly_charges,
                'TotalCharges': total_charges
            }

            # Create DataFrame
            input_df = pd.DataFrame([input_data])

            # Feature Engineering
            input_df['AvgChargePerMonth'] = input_df['TotalCharges'] / (input_df['tenure'] + 1)
            input_df['TenureGroup'] = pd.cut(input_df['tenure'], bins=[0, 12, 24, 48, 100],
                                             labels=['0-12', '13-24', '25-48', '49+'])

            # Encode
            X_input = input_df.copy()
            for col in X_input.columns:
                if col in le_dict:
                    X_input[col] = le_dict[col].transform(X_input[col].astype(str))

            # Ensure same column order
            X_input = X_input[feature_names]

            # Predict
            prediction = model.predict(X_input)[0]
            probability = model.predict_proba(X_input)[0]

            # Display results
            st.markdown("---")
            st.subheader("📊 Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                if prediction == 1:
                    st.error(f"⚠️ **Churn Predicted: YES**")
                    st.metric("Churn Probability", f"{probability[1]:.2%}")
                else:
                    st.success(f"✅ **Churn Predicted: NO**")
                    st.metric("No Churn Probability", f"{probability[0]:.2%}")

            with col2:
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.bar(['No Churn', 'Churn'], probability, color=['#2ecc71', '#e74c3c'])
                ax.set_ylabel("Probability", fontsize=12)
                ax.set_title("Churn Prediction Probabilities", fontsize=14, fontweight='bold')
                ax.set_ylim(0, 1)
                for i, v in enumerate(probability):
                    ax.text(i, v + 0.02, f'{v:.2%}', ha='center', fontweight='bold')
                st.pyplot(fig)


elif page == "📊 Model Insights (SHAP)":
    st.header("📊 Model Interpretability with SHAP")

    if 'model' not in st.session_state:
        st.warning("⚠️ Please train the model first in the 'Model Training & Evaluation' page.")
    else:
        model = st.session_state['model']
        X_test = st.session_state['X_test']
        feature_names = st.session_state['feature_names']

        # Get actual feature names from X_test if available
        if hasattr(X_test, 'columns'):
            actual_feature_names = X_test.columns.tolist()
        elif hasattr(model, 'feature_names_in_'):
            actual_feature_names = model.feature_names_in_.tolist()
        else:
            actual_feature_names = feature_names

        st.info("💡 SHAP (SHapley Additive exPlanations) values explain the output of machine learning models.")

        if st.button("🔍 Generate SHAP Analysis", type="primary", use_container_width=True):
            with st.spinner("Computing SHAP values... This may take a minute."):
                # Create SHAP explainer
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test[:100])  # Use subset for speed

                st.success("✅ SHAP analysis completed!")

                # Summary Plot
                st.subheader("📊 SHAP Summary Plot")
                fig, ax = plt.subplots(figsize=(12, 8))
                shap.summary_plot(shap_values, X_test[:100], feature_names=actual_feature_names,
                                  show=False, plot_type="bar")
                st.pyplot(fig)

                # Detailed Summary Plot
                st.subheader("🎨 SHAP Detailed Summary Plot")
                fig, ax = plt.subplots(figsize=(12, 10))
                shap.summary_plot(shap_values, X_test[:100], feature_names=actual_feature_names,
                                  show=False)
                st.pyplot(fig)

                # Waterfall Plot for a single prediction
                st.subheader("💧 SHAP Waterfall Plot (Sample Prediction)")
                max_idx = min(99, len(X_test) - 1)
                sample_idx = st.slider("Select Sample Index", 0, max_idx, 0)

                # Handle both DataFrame and numpy array
                if isinstance(X_test, pd.DataFrame):
                    sample_data = X_test.iloc[sample_idx].values
                else:
                    sample_data = X_test[sample_idx]

                fig, ax = plt.subplots(figsize=(12, 8))
                shap.waterfall_plot(
                    shap.Explanation(
                        values=shap_values[sample_idx],
                        base_values=explainer.expected_value,
                        data=sample_data,
                        feature_names=actual_feature_names
                    ),
                    show=False
                )
                st.pyplot(fig)

                # Feature Importance from SHAP
                st.subheader("🔝 SHAP Feature Importance")
                shap_importance = pd.DataFrame({
                    'feature': actual_feature_names,
                    'importance': np.abs(shap_values).mean(0)
                }).sort_values('importance', ascending=False).head(15)

                fig, ax = plt.subplots(figsize=(10, 8))
                ax.barh(shap_importance['feature'], shap_importance['importance'], color='#9b59b6')
                ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
                ax.set_title("Top 15 Features by SHAP Importance", fontsize=14, fontweight='bold')
                ax.invert_yaxis()
                st.pyplot(fig)

                st.dataframe(shap_importance, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; padding: 20px;'>"
    "Advanced Customer Churn Analytics Dashboard | Built with Streamlit, XGBoost & SHAP"
    "</div>",
    unsafe_allow_html=True
)
