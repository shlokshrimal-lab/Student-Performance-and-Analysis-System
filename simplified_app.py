
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config for better layout
st.set_page_config(layout="wide")

st.title('Simplified Student Performance Predictor 🎓')
st.write('Upload a CSV, and this app will predict student performance (G3) using a Random Forest model.')

# --- Data Loading ---
st.header('1. Upload Your Data')
st.write('Please upload your student performance dataset (CSV format). It should contain a 'G3' column as the target.')

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.success('Data loaded successfully!')
    st.subheader('Raw Data Preview:')
    st.dataframe(data.head())

    # --- Data Preprocessing and Model Training (Simplified) ---
    st.header('2. Model Training & Evaluation')

    if 'G3' in data.columns:
        target = 'G3'
        # Select numerical features for simplicity.
        numerical_features = data.select_dtypes(include=np.number).columns.tolist()
        features = [f for f in numerical_features if f != target]
        
        if not features:
            st.error("No suitable numerical features found for prediction. Please ensure your dataset has numerical features other than 'G3'.")
        else:
            st.write(f"Target variable: **{target}**")
            st.write(f"Using numerical features for prediction: {', '.join(features)}")
            
            X = data[features]
            y = data[target]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            st.write(f"Training set size: {len(X_train)} samples")
            st.write(f"Test set size: {len(X_test)} samples")

            st.write('Training a Random Forest Regressor with default parameters (100 trees, max depth 10)...')
            model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
            model.fit(X_train, y_train)
            st.success('Model trained successfully!')

            # --- Model Evaluation ---
            y_pred = model.predict(X_test)
            
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            st.subheader('Model Performance:')
            st.write(f"Mean Absolute Error (MAE): **{mae:.2f}**")
            st.write(f"R-squared (R2): **{r2:.2f}**")
            
            st.subheader('Prediction vs. Actual Plot')
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.scatterplot(x=y_test, y=y_pred, ax=ax)
            ax.set_xlabel('Actual Grades')
            ax.set_ylabel('Predicted Grades')
            ax.set_title('Actual vs. Predicted Student Grades')
            st.pyplot(fig)

            # --- Interactive Prediction ---
            st.header('3. Make an Interactive Prediction')
            st.write('Adjust the input features below to get a new predicted final grade.')

            prediction_inputs = {}
            for feature in features:
                min_val = X[feature].min()
                max_val = X[feature].max()
                default_val = X[feature].mean()
                prediction_inputs[feature] = st.slider(f'Input for {feature}', float(min_val), float(max_val), float(default_val))

            if st.button('Predict Final Grade'):
                input_df = pd.DataFrame([prediction_inputs])
                new_prediction = model.predict(input_df)[0]
                st.success(f"Predicted Final Grade (G3): **{new_prediction:.2f}**")

    else:
        st.error("The uploaded CSV does not contain a 'G3' column, which is assumed to be the target variable. Please adjust your data or the target variable name.")
else:
    st.info('Awaiting CSV file upload to start the analysis.')
