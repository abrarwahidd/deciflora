import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV
import joblib
import os

# Load data
df = pd.read_csv('dataset/Crop_recommendation.csv')
X = df.drop('label', axis=1)
y = df['label']

# Label encoding
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# Standard scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for column names (optional)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns)

# Define base XGBoost model
xgb_base = xgb.XGBClassifier(
    objective='multi:softprob',
    eval_metric='mlogloss',
    tree_method='hist',
    random_state=42
)

# Hyperparameter search space
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1, 0.2]
}

# Randomized search
random_search = RandomizedSearchCV(
    xgb_base, param_distributions=param_dist, n_iter=10,
    scoring='accuracy', cv=3, random_state=42, n_jobs=-1
)
random_search.fit(X_train_scaled, y_train)

best_xgb = random_search.best_estimator_
xgb_pred = best_xgb.predict(X_test_scaled)
xgb_acc = accuracy_score(y_test, xgb_pred)
print(f'XGBoost Accuracy: {xgb_acc*100:.2f}%')

# Ensure model directory exists
os.makedirs('model', exist_ok=True)

# Save model
best_xgb.save_model('model/xgb_model.json')
# Save scaler and label encoder
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(le, 'model/label_encoder.pkl')

print('Model, scaler, and label encoder saved to model/')