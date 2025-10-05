# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set seaborn style
sns.set(style="whitegrid")

# Task 1: Load and Explore the Dataset
try:
    # Load Iris dataset from sklearn
    iris_raw = load_iris()
    iris_df = pd.DataFrame(data=iris_raw.data, columns=iris_raw.feature_names)
    iris_df['species'] = pd.Categorical.from_codes(iris_raw.target, iris_raw.target_names)

    print("First five rows of the dataset:")
    print(iris_df.head())

    print("\nData types and missing values:")
    print(iris_df.info())
    print("\nMissing values per column:")
    print(iris_df.isnull().sum())

    # No missing values in this dataset, but here's how you'd handle them:
    # iris_df = iris_df.dropna() or iris_df.fillna(method='ffill')

except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis
print("\nBasic statistics:")
print(iris_df.describe())

print("\nMean values grouped by species:")
grouped_means = iris_df.groupby('species').mean()
print(grouped_means)

# Task 3: Data Visualization

# Line chart (simulated time-series using index)
plt.figure(figsize=(10, 5))
plt.plot(iris_df.index, iris_df['sepal length (cm)'], label='Sepal Length')
plt.plot(iris_df.index, iris_df['petal length (cm)'], label='Petal Length')
plt.title('Sepal and Petal Length Over Index')
plt.xlabel('Index')
plt.ylabel('Length (cm)')
plt.legend()
plt.tight_layout()
plt.show()

# Bar chart: Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x=grouped_means.index, y=grouped_means['petal length (cm)'])
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.tight_layout()
plt.show()

# Histogram: Distribution of sepal width
plt.figure(figsize=(8, 5))
sns.histplot(iris_df['sepal width (cm)'], bins=20, kde=True)
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# Scatter plot: Sepal length vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(data=iris_df, x='sepal length (cm)', y='petal length (cm)', hue='species')
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.show()