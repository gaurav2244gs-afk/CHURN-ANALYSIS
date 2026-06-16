import pandas as pd
import numpy as np
import os
import joblib 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

def main():
    print("🚀 Starting Machine Learning Pipeline...")

    # 1. Define file paths (assuming script is run from the repository root)
    features_path = os.path.join('data', 'ecommerce_customer_features.csv')
    targets_path = os.path.join('data', 'ecommerce_customer_targets.csv')
    model_output_path = 'churn_model.pkl'

    # 2. Load Data
    print("📊 Loading datasets...")
    features = pd.read_csv(features_path)
    targets = pd.read_csv(targets_path)
    df = pd.merge(features, targets, on='Customer_ID')

    # 3. Feature Engineering & Preprocessing
    print("⚙️ Engineering features...")
    df['CLV'] = df['avg_order_value'] * df['total_orders']
    df['loyalty_member'] = df['loyalty_member'].map({'Yes': 1, 'No': 0})
    df['churn_num'] = df['churned'].map({'Yes': 1, 'No': 0})

    # 4. Separate Features (X) and Target (y)
    X = df.drop(columns=['Customer_ID', 'churned', 'churn_num', 'CLV'])
    y = df['churn_num']

    # 5. Train/Test Split
    print("✂️ Splitting data into Training and Testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6. Initialize and Train Model
    print("🧠 Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        random_state=42, 
        class_weight='balanced'
    )
    rf_model.fit(X_train, y_train)

    # 7. Model Evaluation
    print("📈 Evaluating Model Performance...")
    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))
    
    auc_score = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {auc_score:.4f}\n")

    # 8. Save the Trained Model
    print(f"💾 Saving trained model to {model_output_path}...")
    joblib.dump(rf_model, model_output_path)
    print("✅ Pipeline completed successfully!")

# This tells Python to run the main() function only if this file is executed directly
if __name__ == "__main__":
    main()