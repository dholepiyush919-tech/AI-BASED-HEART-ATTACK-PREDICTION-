
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/heart.csv")

# Display first five records
print("\nFirst Five Records:")
print(data.head())

# Display dataset information
print("\nDataset Information:")
print(data.info())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(data.describe())

# Target variable distribution
print("\nTarget Distribution:")
print(data["num"].value_counts())

# Create target distribution graph
plt.figure(figsize=(7, 5))
sns.countplot(x="num", data=data)
plt.title("Heart Disease Target Distribution")
plt.xlabel("Target Value")
plt.ylabel("Number of Records")
plt.savefig("target_distribution.png")
plt.show()

# Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(data.corr(numeric_only=True), annot=True,
            cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nEDA Completed Successfully!")
