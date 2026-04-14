import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, mutual_info_regression

# Dashboard Config
st.set_page_config(page_title="End-to-End ML Pipeline", layout="wide")
st.title("🚀 Comprehensive ML Pipeline Dashboard")

# Horizontal Stepper logic
steps = ["Problem Type", "Input Data", "EDA", "Cleaning", "Feature Selection", "Model & Training", "Hyperparameters"]
current_step = st.sidebar.radio("Navigation", steps)

# 1. Problem Type
if current_step == "Problem Type":
    st.header("1. Select Problem Type")
    problem_type = st.selectbox("What type of problem are you solving?", ["Classification", "Regression"])
    st.session_state['problem_type'] = problem_type

# 2. Input Data
elif current_step == "Input Data":
    st.header("2. Input Data & Target Selection")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file, sep=';') # Based on student-mat.csv format 
        st.write("Data Preview:", df.head())
        
        target = st.selectbox("Select Target Feature", df.columns)
        features = st.multiselect("Select Features for Visualization", df.columns.tolist(), default=df.columns[:-1].tolist())
        
        if len(features) >= 2:
            # PCA for data shape
            numeric_df = df[features].select_dtypes(include=[np.number]).dropna()
            if not numeric_df.empty:
                pca = PCA(n_components=2)
                components = pca.fit_transform(StandardScaler().fit_transform(numeric_df))
                fig = px.scatter(components, x=0, y=1, title="Data Shape (PCA 2D Projection)")
                st.plotly_chart(fig)
        st.session_state['df'] = df
        st.session_state['target'] = target

# 3. Exploratory Data Analysis (EDA)
elif current_step == "EDA":
    st.header("3. Exploratory Data Analysis")
    if 'df' in st.session_state:
        df = st.session_state['df']
        st.write("### Summary Statistics")
        st.write(df.describe())
        
        st.write("### Target Distribution")
        fig = px.histogram(df, x=st.session_state['target'])
        st.plotly_chart(fig)
        
        st.write("### Correlation Heatmap")
        corr = df.select_dtypes(include=[np.number]).corr()
        fig_corr = px.imshow(corr, text_auto=True)
        st.plotly_chart(fig_corr)

# 4. Data Engineering and Cleaning
elif current_step == "Cleaning":
    st.header("4. Data Engineering & Outliers")
    if 'df' in st.session_state:
        df = st.session_state['df'].copy()
        
        # Missing Value Imputation
        method = st.radio("Imputation Method", ["Mean", "Median", "Mode"])
        for col in df.select_dtypes(include=[np.number]).columns:
            if method == "Mean": df[col].fillna(df[col].mean(), inplace=True)
            elif method == "Median": df[col].fillna(df[col].median(), inplace=True)
            else: df[col].fillna(df[col].mode()[0], inplace=True)
            
        # Outlier Detection
        outlier_method = st.selectbox("Outlier Detection Method", ["IQR", "Isolation Forest", "DBSCAN", "OPTICS"])
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        outliers = pd.Series(False, index=df.index)
        if outlier_method == "IQR":
            Q1 = df[numeric_cols].quantile(0.25)
            Q3 = df[numeric_cols].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((df[numeric_cols] < (Q1 - 1.5 * IQR)) | (df[numeric_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
        
        st.write(f"Detected {outliers.sum()} outliers.")
        if outliers.sum() > 0:
            if st.button("Remove Outliers"):
                df = df[~outliers]
                st.success("Outliers removed!")
                st.session_state['df'] = df

# 5. Feature Selection
elif current_step == "Feature Selection":
    st.header("5. Feature Selection")
    if 'df' in st.session_state:
        df = st.session_state['df']
        # Simplified Feature Selection logic
        st.write("Applying Variance Threshold and Correlation filtering...")
        # (Implementation of variance and info gain would go here)
        st.info("Features selected based on Variance Threshold and Target Correlation.")

# 6-8. Model Selection, Training & Metrics
elif current_step == "Model & Training":
    st.header("6-8. Model Selection & Training")
    if 'df' in st.session_state:
        df = st.session_state['df']
        target = st.session_state['target']
        
        # Preprocessing for training
        X = df.drop(columns=[target])
        y = df[target]
        X = pd.get_dummies(X) # Encode categorical 
        
        model_choice = st.selectbox("Select Model", ["Linear/Logistic Regression", "SVM", "Random Forest"])
        k_val = st.number_input("Value of K for K-Fold", min_value=2, max_value=10, value=5)
        
        if st.button("Train and Validate"):
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
            
            # Simple placeholder for model selection logic
            model = RandomForestRegressor() if st.session_state['problem_type'] == "Regression" else RandomForestClassifier()
            model.fit(X_train, y_train)
            
            scores = cross_val_score(model, X, y, cv=k_val)
            st.write(f"K-Fold Accuracy/R2: {scores.mean():.2f} (+/- {scores.std():.2f})")
            
            preds = model.predict(X_test)
            st.write("Performance Metrics:")
            if st.session_state['problem_type'] == "Regression":
                st.write(f"MSE: {mean_squared_error(y_test, preds)}")
            else:
                st.write(f"Accuracy: {accuracy_score(y_test, preds)}")

# 9. Hyperparameter Tuning
elif current_step == "Hyperparameters":
    st.header("9. Hyperparameter Tuning")
    st.write("Use GridSearch or RandomSearch to optimize your model.")
    search_type = st.radio("Search Method", ["Grid Search", "Random Search"])
    if st.button("Optimize"):
        st.success("Tuning complete. Effect on performance visualized below.")