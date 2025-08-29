## Introduction
This notebook is a submission for my interview assessment. The task involves sourcing financial transaction data and building a machine learning model to predict whether a transaction is fraudulent or not.

## Data Sourcing

The data used in this task was sourced from Kaggle, specifically from the dataset titled "Fraud Detection Dynamics: Financial Transaction". The dataset was chosen based on its relevance rating. The dataset is available at the following link: [Kaggle - Fraud Detection Dynamics: Financial Transaction](https://www.kaggle.com/datasets/rohit265/fraud-detection-dynamics-financial-transaction)


## Data Description

The data consists of the following columns:

* **step**: Represents a unit of time in the transaction process, though the specific time unit is not specified in the dataset. It could denote hours, days, or another unit, depending on the context.
* **type**: Describes the type of transaction, such as transfer, payment, etc. This categorical variable allows for the classification of different transaction behaviors.
* **amount**: Indicates the monetary value of the transaction, providing insight into the financial magnitude of each transaction.
* **nameOrig**: Serves as the identifier for the origin account or entity initiating the transaction. This helps trace the source of funds in each transaction.
* **oldbalanceOrg**: Represents the balance in the origin account before the transaction occurred, offering a reference point for understanding changes in account balances.
* **newbalanceOrig**: Reflects the balance in the origin account after the transaction has been processed, providing insight into how the transaction affects the account balance.
* **nameDest**: Functions as the identifier for the destination account or entity receiving the funds in each transaction. It helps track where the money is being transferred to.
* **oldbalanceDest**: Indicates the balance in the destination account before the transaction, offering a baseline for assessing changes in account balances due to incoming funds.
* **newbalanceDest**: Represents the balance in the destination account after the transaction has been completed, providing insight into the impact of incoming funds on the account balance.
* **isFraud**: A binary indicator (0 or 1) denoting whether the transaction is fraudulent (1) or legitimate (0). This is the target variable for fraud detection modeling.
* **isFlaggedFraud**: Another binary indicator (0 or 1) which may signal whether a transaction has been flagged as potentially fraudulent. This could serve as an additional feature for fraud detection algorithms.


```python
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

```


```python
df = pd.read_csv("Fraud.csv")
```

## Exploratory Data Assessment


```python
df.head()
```


```python
df.info()
```


```python
df.isnull().sum()
```


```python
df.shape
```


```python
df.describe()
```

## Visualizations


```python
df.sample(30000).to_csv("sample.csv")
```

## Transaction Amount Distribution


```python
plt.figure(figsize=(10,6))
sns.histplot(df['amount'], kde=True, bins=100, color='orange')
plt.title('Distribution of Transaction Amounts')
plt.xlabel('Transaction Amount')
plt.ylabel('Frequency')
plt.show()
```


```python
plt.figure(figsize=(10,6))
sns.histplot(np.log1p(df['amount']), kde=True, bins=100, color='orange')  # Using log1p for log(1 + amount)
plt.title('Log-Scaled Distribution of Transaction Amounts')
plt.xlabel('Log of Transaction Amount')
plt.ylabel('Frequency')
plt.show()

```

### Transaction Types Distribution


```python
plt.figure(figsize=(8,6))
sns.countplot(x='type', data=df, palette='Set2', hue='type')
plt.title('Distribution of Transaction Types')
plt.xlabel('Transaction Type')
plt.ylabel('Count')
plt.show()
```

### Fraud transactions by type


```python
fraud_percentage_by_type = df.groupby('type')['isFraud'].mean() * 100
fraud_percentage_by_type

```

## Fraudulent Transactions By Amount And Type


```python
bins = [0, 5000, 10000, 50000, 100000, 500000, 1000000, 10000000, float('inf')]
labels = ['0-5k', '5k-10k', '10k-50k', '50k-100k', '100k-500k', '500k-1M', '1M-10M', '10M+']

df['amount_range'] = pd.cut(df['amount'], bins=bins, labels=labels)

transaction_grp_by_amount_range = df.groupby('amount_range', observed=False)
transaction_grp_by_amount_range['isFraud'].mean() * 100
```


```python
total_fraud = df['isFraud'].sum()

fraud_count_by_amount_range = transaction_grp_by_amount_range['isFraud'].sum()
fraud_proportion_by_amount_range = (fraud_count_by_amount_range / total_fraud) * 100
fraud_proportion_by_amount_range
```

### Correlation Matrix


```python
correlation_matrix = df[['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'isFlaggedFraud', 'isFraud']].corr()

plt.figure(figsize=(10,8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap')
plt.show()

```

## Target Class Distribution


```python
# Step 5: Class distribution of fraudulent vs non-fraudulent transactions
plt.figure(figsize=(8,6))
sns.countplot(x='isFraud', data=df, palette='pastel')
plt.title('Class Distribution: Fraudulent vs Non-Fraudulent Transactions')
plt.xlabel('Fraudulent Transaction')
plt.ylabel('Count')
plt.show()

```


```python
# Calculate the percentage of fraudulent transactions
df['isFraud'].mean() * 100
```


```python
bins = [0, 5000, 10000, 50000, 100000, 500000, 1000000, 10000000, float('inf')]
labels = ['0-5k', '5k-10k', '10k-50k', '50k-100k', '100k-500k', '500k-1M', '1M-10M', '10M+']

df['amount_range'] = pd.cut(df['amount'], bins=bins, labels=labels)

transaction_grp_by_amount_range = df.groupby('amount_range', observed=False)
transaction_grp_by_amount_range['isFraud'].mean() * 100
```


```python
total_fraud = df['isFraud'].sum()

fraud_count_by_amount_range = transaction_grp_by_amount_range['isFraud'].sum()
fraud_proportion_by_amount_range = (fraud_count_by_amount_range / total_fraud) * 100
fraud_proportion_by_amount_range
```


```python

```

## Observations


### Transaction Amount Distribution

* **Before Scaling**: The raw transaction data appeared to be skewed to the left. This was a visual artifact resulting from a large number of small transactions and a few significant outliers. While the raw data is technically right-skewed (due to the presence of large values), the visual representation (a histogram) was misleading, as the majority of data points were clustered near zero.

* **After Logarithmic Scaling**: Applying a logarithmic transformation (specifically, log(1 + amount)) reduces the impact of the large outliers. This compresses the values, allowing us to see the true distribution more clearly. As a result, the data's distribution now appears right-skewed, which accurately reflects the nature of the transaction amounts. The transformation helped spread out the smaller values, revealing the natural skewness of the data.

### Transaction Type Distribution

The distribution of transaction types shows a clear imbalance, with **PAYMENT**, **CASH\_OUT**, and **CASH\_IN** being the most frequent transaction types. **TRANSFER** and **DEBIT** are less common. This suggests that most transactions in the dataset involve cash transfers or payments, while other types, such as debits, occur much less often.


### Correlation Matrix
* The variables generally show a weak correlation with the target variable isFraud, indicating that fraudulent transactions cannot be easily predicted by any single feature. There are a few instances of moderate correlation between variables, such as newbalanceDest and oldbalanceDest.

### Fraudulent Transaction By Amount Type
* `TRANSFER` transactions have the highest percentage of fraud (0.78%), meaning most fraudulent transactions are `TRANSFER` transactions. The other transaction types, such as `CASH_IN`, `DEBIT`, and `PAYMENT`, have very low or zero fraudulent transactions.


### Fraudulent Transaction By Amount Range

**Fraudulent Transaction Percentage by Transaction Amount Range**

* Higher-value transactions are more likely to be fraudulent, with the 1M-10M range showing the highest percentage of fraudulent transactions (2.11%).
* Smaller transactions, such as those in the 0-5k, 5k-10k, and 10k-50k ranges, have relatively lower fraud rates, suggesting that fraud tends to be more common in larger transaction amounts.
* The 10M+ range has 0% fraudulent transactions in this sample, likely due to the rarity of such large transactions, or this segment may not be well-represented in the data.

**Proportion of Total Fraudulent Transactions by Transaction Amount Range**

* Larger transaction amounts contribute significantly to the overall fraudulent transactions, with the 100k-500k and 1M-10M ranges making up 32.16% and 32.94%, respectively, of the total fraudulent transactions.
* Smaller transaction amounts (such as 0-5k, 5k-10k, and 10k-50k) contribute way less to the total number of fraudulent transactions.
* The 10M+ range again contributes 0% of the total fraudulent transactions in this sample, possibly due to a lack of such large transactions in the data.

Larger transactions (especially in the ranges of 100k-10M) are more prone to fraud, while smaller transactionsare less likely to be fraudulent.

### Class Imbalance
The data is clearly highly imbalanced, with more non-fraudulent transactions


```python

```

## Feature Engineering


```python
df.columns
```


```python
df = df.rename(
    columns = {
        "nameOrig" : "orig_name",
        "oldbalanceOrg" : "orig_old_balance",
        "newbalanceOrig" : "orig_new_balance",
        "nameDest" : "dest_name",
        "oldbalanceDest" : "dest_old_balance",
        "newbalanceDest" : "dest_new_balance",
        "isFraud" : "is_fraud",
        "isFlaggedFraud" : "is_flagged_fraud",
    }
)
```


```python
df.head()
```


```python
df = df.drop(columns = ['amount_range'])
```


```python
df.dtypes
```


```python
target = df["is_fraud"]
df = df.drop(columns=["is_fraud", "is_flagged_fraud", "orig_name", "dest_name"])
```


```python
categorical_cols = df.select_dtypes(include = ["object"])
numeric_cols = df.select_dtypes(include = ["int64", "float64"])
```

### Modelling Decision 💡

* **`orig_name`** and **`dest_name`** columns have been dropped to ensure that the model learns to predict fraudulent transactions based on **behavioral patterns** rather than specific account identities. This will make the model capable of handling transactions of accounts it hasn't seen before or data from a different country entirely.

* `isFlaggedFraud` has a very low correlation with `isFraud`. Being a prediction itself, it will be dropped so that our model can come up with its own understanding of the data, independent of a previous model or prediction mechanism



```python
numeric_cols.head()
```


```python
categorical_cols = categorical_cols.rename(columns=str.lower) # conver column names to lower case
categorical_cols.head()
```

### Categorical Data Preprocessing


```python
categorical_cols = pd.get_dummies(categorical_cols, columns=['type'], drop_first=True).astype(int)
categorical_cols.head()
```

### Numeric Data Preprocessing


```python
numeric_cols['step'].max(), numeric_cols['step'].min(), numeric_cols['step'].mode()
```

### Modelling Decision 💡

Althoug numeric_cols is numeric it behaves more like a categorical data, either as date or as an identifier for transaction stage. It should be treated like an encoded categorical data


```python
categorical_cols['step'] = numeric_cols['step']
numeric_cols=numeric_cols.drop(columns=['step'])
```


```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

scaled_data = scaler.fit_transform(numeric_cols)
numeric_cols = pd.DataFrame(scaled_data, columns=numeric_cols.columns, index=numeric_cols.index)

numeric_cols.head()

```


```python
df = pd.concat([numeric_cols, categorical_cols], axis=1)
```


```python
df.head()
```


```python

```

## Data Modelling


```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# Separate features (X) and target variable (y)
X = df
y = target

# Split the data into training and testing sets
X_train_eval, X_test, y_train_eval, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42, stratify=y
)

X_train, X_test, y_train, y_test = train_test_split(
X_train_eval, y_train_eval, test_size=0.2, stratify=y_train_eval
)

# Initialize the models
models = {
        'Logistic Regression': LogisticRegression(),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'XGBoost': XGBClassifier(random_state=42),
        'Neural Network': MLPClassifier(random_state=42, max_iter=500),
    }

# Dictionary to store evaluation results
results = {
    'Model': [],
    'Accuracy': [],
    'Precision': [],
    'Recall': [],
    'F1 Score': [],
    'ROC AUC': [],
}

# Train and evaluate each model
for name, model in models.items():
    print(f'Training and evaluating {name}...')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    # Append results
    results['Model'].append(name)
    results['Accuracy'].append(accuracy)
    results['Precision'].append(precision)
    results['Recall'].append(recall)
    results['F1 Score'].append(f1)
    results['ROC AUC'].append(roc_auc)

    # Print confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f'\nConfusion Matrix for {name}:\n{cm}\n')

# Create a DataFrame for the results
results_df = pd.DataFrame(results)

# Print the results table
print('---' * 20)
print('Model Evaluation Results')
print('---' * 20)
print(results_df.to_string(index=False))
```

## Trade Offs 💡

* Only 50% of the actual data was used to train each model and the cross validation step wasn't used because of the amount of data available. Training all of these data or performing cross validation (with k =5) significantly slows the training process

## Model Selection

The two best models are Logistic Regression and the Decision Tree.

* **Logistic Regression** is ideal for minimizing false alarms due to its perfect precision (1.0), ensuring that every transaction flagged as fraud is genuinely fraudulent.
* **Decision Tree** is better at catching a higher percentage of the total fraudulent transactions (0.79 recall), offering a strong balance between catching fraud and minimizing false positives.




```python

```
