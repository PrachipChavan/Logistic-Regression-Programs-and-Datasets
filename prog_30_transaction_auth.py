"""
Program 30: Online Transaction Authorization Classification using Logistic Regression
Topic Description: Predicts whether a transaction is blocked (1) or approved (0) based on geographical mismatch score and hourly velocity.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def main():
    print("=" * 80)
    print(" PROGRAM 30: Online Transaction Authorization CLASSIFICATION USING LOGISTIC REGRESSION ")
    print("=" * 80)
    
    # 1. Load or Generate Dataset
    dataset_path = os.path.join('datasets', 'prog_30_transaction_auth.csv')
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}. Generating demo dataset...")
        os.makedirs('datasets', exist_ok=True)
        np.random.seed(42)
        n_samples = 300
        data_dict = {}
        data_dict['location_mismatch_score'] = np.random.uniform(0.0, 10.0, n_samples)
        data_dict['velocity_count_1h'] = np.random.uniform(1, 15, n_samples)
        z = 4.5 + -0.8 * data_dict['location_mismatch_score'] + -0.4 * data_dict['velocity_count_1h']
        prob = 1.0 / (1.0 + np.exp(-z))
        data_dict['approved'] = np.random.binomial(1, prob).astype(float)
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
    features = ['location_mismatch_score', 'velocity_count_1h']
    X = df[features]
    y = df['approved']
    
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
    custom_data = pd.DataFrame({'location_mismatch_score': [2.5], 'velocity_count_1h': [3.0]})
    custom_pred = model.predict(custom_data)[0]
    custom_prob = model.predict_proba(custom_data)[0][1]
    print("Making prediction for custom input:")
    print("  location_mismatch_score: 2.5\n  velocity_count_1h: 3.0")
    print(f"Predicted Class (Threshold=0.5): {int(custom_pred)}")
    print(f"Probability of Positive Class (1): {custom_prob:.4f}")

if __name__ == "__main__":
    main()
