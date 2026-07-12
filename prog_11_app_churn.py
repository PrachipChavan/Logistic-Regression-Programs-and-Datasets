"""
Program 11: Mobile App Churn Classification using Logistic Regression
Topic Description: Predicts whether an app user uninstalls the app (1) or keeps it (0) based on weekly usage and crash counts.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def main():
    print("=" * 80)
    print(" PROGRAM 11: Mobile App Churn CLASSIFICATION USING LOGISTIC REGRESSION ")
    print("=" * 80)
    
    # 1. Load or Generate Dataset
    dataset_path = os.path.join('datasets', 'prog_11_app_churn.csv')
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}. Generating demo dataset...")
        os.makedirs('datasets', exist_ok=True)
        np.random.seed(42)
        n_samples = 300
        data_dict = {}
        data_dict['weekly_usage_mins'] = np.random.uniform(10, 1000, n_samples)
        data_dict['app_crashes'] = np.random.randint(0, 8, n_samples).astype(float)
        z = 0.5 + -0.003 * data_dict['weekly_usage_mins'] + 0.4 * data_dict['app_crashes']
        prob = 1.0 / (1.0 + np.exp(-z))
        data_dict['uninstalled'] = np.random.binomial(1, prob).astype(float)
        df_gen = pd.DataFrame(data_dict)
        df_gen.to_csv(dataset_path, index=False)
        print(f"Demo dataset created and saved to {dataset_path}.")
    
    # Load dataset using pandas
    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    print("\nDataset Summary (First 5 Rows):")
    print(df.head().to_string(index=False))
    print(f"\nTotal Samples: {len(df)}")
    
    # 2. Extract features (X) and target (y)
    features = ['weekly_usage_mins', 'app_crashes']
    X = df[features]
    y = df['uninstalled']
    
    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train Logistic Regression Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    # 5. Output model coefficients
    print("\nModel Parameters & Trained Coefficients (Log-Odds):")
    print(f"  Intercept (Base Constant): {model.intercept_[0]:.4f}")
    for col, coef in zip(features, model.coef_[0]):
        print(f"  Coefficient for '{col}': {coef:.4f}")
        
    # 6. Predict on Test Set and Evaluate
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print("\nModel Evaluation Metrics:")
    print(f"  Accuracy Score               : {accuracy:.4f}")
    print(f"  Precision Score              : {precision:.4f}")
    print(f"  Recall Score                 : {recall:.4f}")
    print(f"  F1-Score                     : {f1:.4f}")
    
    # Format Confusion Matrix nicely as a DataFrame
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm, 
        index=['Actual Negative (0)', 'Actual Positive (1)'],
        columns=['Predicted Negative (0)', 'Predicted Positive (1)']
    )
    print("\nConfusion Matrix:")
    print(cm_df)
    
    # 7. Example Prediction for a custom record
    print("\nCustom Prediction Example:")
    custom_data = pd.DataFrame({'weekly_usage_mins': [240.0], 'app_crashes': [1.0]})
    custom_pred = model.predict(custom_data)[0]
    custom_prob = model.predict_proba(custom_data)[0][1]
    print("Making prediction for custom input:")
    print("  weekly_usage_mins: 240.0\n  app_crashes: 1.0")
    print(f"Predicted Class (Threshold=0.5): {int(custom_pred)}")
    print(f"Probability of Positive Class (1): {custom_prob:.4f}")

if __name__ == "__main__":
    main()
