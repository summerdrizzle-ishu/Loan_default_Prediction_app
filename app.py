import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt

st.set_page_config(page_title="Loan Default Prediction App", layout="wide")
st.markdown(
    "<h1 style='font-size:2.8rem;margin-bottom:0.3em;'>Loan Default Prediction App</h1>",
    unsafe_allow_html=True
)

st.subheader("Dataset Upload")
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    sample_size = 5000
    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)
        st.info(f"Using a random sample of {sample_size} rows for faster processing.")

    st.write("### Dataset Preview")
    st.dataframe(df.head(100))
    st.write(f"Dataset has {df.shape[0]} rows and {df.shape[1]} columns")

    target_col = st.selectbox("Select Target Column", df.columns)

    if target_col:
        try:
            X = df.drop(columns=[target_col])
            y = df[target_col]
            for col in X.select_dtypes(include='object').columns:
                X[col] = X[col].astype("category")

            cat_cols = [col for col in X.columns if str(X[col].dtype) == "category"]
            X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True, sparse=True)

    
            X_train, X_test, y_train, y_test = train_test_split(
                X_encoded, y, test_size=0.2, random_state=42
            )

            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            st.success("Model trained successfully!")


            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

            st.markdown("### Model Evaluation Metrics")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{acc:.2f}")
            col2.metric("Precision", f"{prec:.2f}")
            col3.metric("Recall", f"{rec:.2f}")
            col4.metric("F1 Score", f"{f1:.2f}")

 
            st.write("### Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            st.dataframe(pd.DataFrame(cm))


            st.write("### Feature Importance (Top 10)")
            importances = model.feature_importances_
            feat_names = X_encoded.columns
            feat_df = pd.DataFrame({"feature": feat_names, "importance": importances})
            feat_df = feat_df.sort_values("importance", ascending=False).head(10)

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(feat_df["feature"], feat_df["importance"], color="steelblue")
            ax.invert_yaxis()
            ax.set_xlabel("Importance")
            st.pyplot(fig)

            with open("loan_model.pkl", "wb") as f:
                pickle.dump(model, f)
            st.write("📂 Model saved as **loan_model.pkl**")
            with open("loan_model.pkl", "rb") as f:
                st.download_button("⬇️ Download Trained Model", f, file_name="loan_model.pkl")


            st.write("### Manual Prediction")
            manual_input = {}
            for col in X.columns:
                if str(X[col].dtype) == "category":
                    manual_input[col] = st.selectbox(f"Select {col}", X[col].cat.categories)
                else:
                    min_val = float(X[col].min()) if not X[col].isnull().all() else 0.0
                    max_val = float(X[col].max()) if not X[col].isnull().all() else 100.0
                    mean_val = float(X[col].mean()) if not X[col].isnull().all() else 0.0
                    manual_input[col] = st.number_input(f"{col}", min_value=min_val, max_value=max_val, value=mean_val)
            if st.button("Predict Default Status"):
                manual_df = pd.DataFrame([manual_input])
                for col in manual_df.select_dtypes(include='object').columns:
                    manual_df[col] = manual_df[col].astype("category")
                manual_df_encoded = pd.get_dummies(manual_df, columns=cat_cols, drop_first=True, sparse=True)
                manual_df_encoded = manual_df_encoded.reindex(columns=X_encoded.columns, fill_value=0)
                prediction = model.predict(manual_df_encoded)
                st.success(f"Predicted Default Status: {prediction[0]}")


            st.write("### Batch Prediction")
            batch_file = st.file_uploader("Upload CSV for batch prediction", type=["csv"], key="batch_predict")
            if batch_file:
                batch_df = pd.read_csv(batch_file)
                for col in batch_df.select_dtypes(include='object').columns:
                    batch_df[col] = batch_df[col].astype("category")
                batch_df_encoded = pd.get_dummies(batch_df, columns=cat_cols, drop_first=True, sparse=True)
                batch_df_encoded = batch_df_encoded.reindex(columns=X_encoded.columns, fill_value=0)
                batch_pred = model.predict(batch_df_encoded)
                batch_df["Predicted Default"] = batch_pred
                st.dataframe(batch_df.head(30))
                csv_exp = batch_df.to_csv(index=False).encode()
                st.download_button("⬇️ Download Batch Predictions", csv_exp, file_name="batch_predictions.csv")

        except Exception as e:
            st.error(f"An error occurred during processing: {e}")
