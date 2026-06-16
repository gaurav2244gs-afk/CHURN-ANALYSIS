# %% [markdown]
# # 📊 Customer Churn Analysis & Prediction
# **Objective:** Decode customer behavior, calculate revenue at risk, and build a Machine Learning model to predict churn.

# %%
# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings('ignore')

# %% [markdown]
# ### 1. Data Loading & Inspection
# Load the raw data and merge the features with the targets using Customer_ID.

# %%
features = pd.read_csv('data/ecommerce_customer_features.csv')
targets = pd.read_csv('data/ecommerce_customer_targets.csv')

# Merge datasets on Customer_ID
df = pd.merge(features, targets, on='Customer_ID')

# Display the first 5 rows to verify
display(df.head())

# Check the baseline churn rate
print("\nOverall Churn Distribution:")
print(df['churned'].value_counts(normalize=True) * 100)

# %% [markdown]
# ### 2. Feature Engineering & Translation
# Translate text categories into binary math and calculate Customer Lifetime Value (CLV).

# %%
# Calculate total historical revenue per customer
df['CLV'] = df['avg_order_value'] * df['total_orders']

# Translate text categories into binary math (1 = Yes, 0 = No)
df['loyalty_member'] = df['loyalty_member'].map({'Yes': 1, 'No': 0})
df['churn_num'] = df['churned'].map({'Yes': 1, 'No': 0})

display(df[['Customer_ID', 'CLV', 'churn_num']].head())

# %% [markdown]
# ### 3. Exploratory Data Analysis (EDA)
# Visualize the financial impact of churn on the business.

# %%
total_revenue = df['CLV'].sum()
revenue_lost = df[df['churn_num'] == 1]['CLV'].sum()

print(f"Total Potential Revenue: ${total_revenue:,.2f}")
print(f"Revenue Lost to Churn: ${revenue_lost:,.2f}")

# Visualize the financial impact
plt.figure(figsize=(7, 7))
plt.pie(
    [total_revenue - revenue_lost, revenue_lost], 
    labels=['Retained Revenue', 'Lost Revenue (Churn)'], 
    autopct='%1.1f%%', 
    colors=['#2ecc71', '#e74c3c'],
    explode=(0, 0.1) # Pop out the red slice slightly
)
plt.title('Revenue Impact Due to Churn')
plt.show()

# %% [markdown]
# ### 4. Preparing the AI's Study Material
# Drop non-predictive or target variables to prevent data leakage, then split the data.

# %%
# X represents our Features (Inputs)
X = df.drop(columns=['Customer_ID', 'churned', 'churn_num', 'CLV'])

# y represents our Target (Output)
y = df['churn_num']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training Data Shape: {X_train.shape}")
print(f"Testing Data Shape: {X_test.shape}")

# %% [markdown]
# ### 5. Training the Random Forest
# Initialize and train the ensemble model.

# %%
# Initialize the model
rf_model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42, 
    class_weight='balanced' # Forces the AI to pay extra attention to churners
)

# Train the model (This is where the math happens!)
rf_model.fit(X_train, y_train)
print("Model Training Complete! 🧠")

# %% [markdown]
# ### 6. Evaluating the AI
# Test the model on the 20% validation set and print performance metrics.

# %%
# Force the model to make predictions
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1] # Grabs the exact percentage probability of churn

# Print the report card
print("--- Model Report Card ---")
print(classification_report(y_test, y_pred))

# Plot a Confusion Matrix
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual Truth')
plt.xlabel('AI Prediction')
plt.show()

# %% [markdown]
# ### 7. Feature Importance (Why do customers leave?)
# Extract the mathematical weights to see which customer behaviors drive churn.

# %%
# Extract the importance weights
feat_importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

# Plot the top drivers of churn
plt.figure(figsize=(10, 6))
sns.barplot(x=feat_importances.values, y=feat_importances.index, palette='magma')
plt.title('Top Predictors of Customer Churn')
plt.xlabel('Influence Score')
plt.show()