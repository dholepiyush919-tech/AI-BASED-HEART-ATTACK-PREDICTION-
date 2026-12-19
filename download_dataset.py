
import pandas as pd
import os
from ucimlrepo import fetch_ucirepo

# Download heart disease dataset
heart_disease = fetch_ucirepo(id=45)

# Get input features
X = heart_disease.data.features

# Get target variable
y = heart_disease.data.targets

# Combine features and target
data = pd.concat([X, y], axis=1)

# Create dataset folder if it doesn't exist
os.makedirs("dataset", exist_ok=True)

# Save dataset
data.to_csv("dataset/heart.csv", index=False)

print("Dataset downloaded successfully!")
print("Dataset shape:", data.shape)
print(data.head())
