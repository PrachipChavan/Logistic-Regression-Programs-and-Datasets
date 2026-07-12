"""
Program 22: Real Estate Deal Closure Classification using Logistic Regression
Topic Description: Predicts whether a listing sells within 30 days (1) or remains unsold (0) based on pricing premium ratio and online views.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def main():
    print("=" * 80)
    print(" PROGRAM 22: Real Estate Deal Closure CLASSIFICATION USING LOGISTIC REGRESSION ")
    print("=" * 80)
    
    # 1. Load or Generate Dataset
    dataset_path = os.path.join('datasets', 'prog_22_deal_closure.csv')
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}. Generating demo dataset...")
        os.makedirs('datasets', exist_ok=True)
        np.random.seed(42)
        n_samples = 300
        data_dict = {}
        data_dict['price_premium_ratio'] = np.random.uniform(0.8, 1.3, n_samples)
        data_dict['page_views_count'] = np.random.uniform(10, 500, n_samples)
        z = 2.0 + -4.0 * data_dict['price_premium_ratio'] + 0.008 * data_dict['page_views_count']
        prob = 1.0 / (1.0 + np.exp(-z))
        data_dict['sold_within_30_days'] = np.random.binomial(1, prob).astype(float)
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
    features = ['price_premium_ratio', 'page_views_count']
    X = df[features]
    y = df['sold_within_30_days']
    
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
    custom_data = pd.DataFrame({'price_premium_ratio': [1.05], 'page_views_count': [150.0]})
    custom_pred = model.predict(custom_data)[0]
    custom_prob = model.predict_proba(custom_data)[0][1]
    print("Making prediction for custom input:")
    print("  price_premium_ratio: 1.05\n  page_views_count: 150.0")
    print(f"Predicted Class (Threshold=0.5): {int(custom_pred)}")
    print(f"Probability of Positive Class (1): {custom_prob:.4f}")

if __name__ == "__main__":
    main()
