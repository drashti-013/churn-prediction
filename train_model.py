import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import pickle
import os
import copy

from scipy import stats # skew, kurtosis
from sklearn.preprocessing import (
    LabelEncoder
)
from sklearn.model_selection import (train_test_split,
    cross_val_score,
    StratifiedKFold
)
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, f1_score,
    roc_auc_score, recall_score,
    confusion_matrix, precision_score,
    ConfusionMatrixDisplay
)


warnings.filterwarnings('ignore')


# ============================================================
# STEP 2: DATA LOAD
# ============================================================

print("\n[1] Loading Data...")

df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')

print(f"    Shape      : {df.shape}")
print(f"    Columns    : {df.columns.tolist()}")
print(f"    Churn      :\n{df['Churn'].value_counts()}")
print(f"    Churn Rate : {df['Churn'].value_counts(normalize=True)['Yes']*100:.1f}%")
print(f"    Data Types :\n{df.dtypes}")
print(f"    First 5 Rows:\n{df.head()}")
print("    Data Load Done!")

# ============================================================
# STEP 3: DATA CLEANING
# ============================================================

print("\n[2] Cleaning Data...")

# 1.Remove extra spaces from column names
df.columns = df.columns.str.strip()

# # 2.Convert TotalCharges column from string to numeric
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'], errors='coerce'
)

# # 3.Fill missing values using median
df['TotalCharges'] = df['TotalCharges'].fillna(
    df['TotalCharges'].median()
)
print(f"    Missing Values : {df.isnull().sum().sum()}")
print(f"    TotalCharges   : {df['TotalCharges'].dtype}")
print("    Cleaning Done!")

# ============================================================
# STEP 4: EDA VISUALIZATION
# ============================================================
print("\n[3] EDA Visualization...")

fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# Graph 1: Churn Distribution
df['Churn'].value_counts().plot(
    kind='bar',
    ax=axes[0,0],
    color=['green','red']
)
axes[0,0].set_title('Churn Distribution', pad=15)

# Graph 2: Monthly Charges Distribution
df['MonthlyCharges'].hist(
    ax=axes[0,1],
    bins=30,
    color='blue',
    edgecolor='white'
)
axes[0,1].set_title('Monthly Charges Distribution', pad=15)

# Graph 3: Tenure Distribution
df['tenure'].hist(
    ax=axes[0,2],
    bins=30,
    color='blue',
    edgecolor='white'
)
axes[0,2].set_title('Tenure Distribution', pad=15)

# Graph 4: Monthly Charges by Churn
df.boxplot(
    column='MonthlyCharges',
    by='Churn',
    ax=axes[1,0]
)
axes[1,0].set_title('Monthly Charges by Churn', pad=15)

# Graph 5: Tenure by Churn
df.boxplot(
    column='tenure',
    by='Churn',
    ax=axes[1,1]
)
axes[1,1].set_title('Tenure by Churn', pad=15)

# Graph 6: Contract vs Churn
pd.crosstab(
    df['Contract'],
    df['Churn']
).plot(
    kind='bar',
    ax=axes[1,2],
    color=['green','red']
)
axes[1,2].set_title('Contract vs Churn', pad=15)

# Main title
fig.suptitle(
    'EDA - Customer Churn Analysis',
    fontsize=18,
    y=1.02
)

# Better spacing
plt.subplots_adjust(
    hspace=0.4,
    wspace=0.3
)

plt.show()

print("    EDA Done!")
# ============================================================
# STEP 5: OUTLIER ANALYSIS
# ============================================================

print("\n[4] Outlier Analysis...")

numerical_cols = ['MonthlyCharges', 'TotalCharges', 'tenure']

for col in numerical_cols:
    skewness = df[col].skew()
    kurtosis = df[col].kurt()
    Q1       = df[col].quantile(0.25)
    Q3       = df[col].quantile(0.75)
    IQR      = Q3 - Q1
    outliers = ((df[col] < Q1 - 1.5*IQR) | 
                (df[col] > Q3 + 1.5*IQR)).sum()

    print(f"\n    {col}:")
    print(f"      Skewness : {skewness:.3f}")
    print(f"      Kurtosis : {kurtosis:.3f}")
    print(f"      Outliers : {outliers}")

# Boxplot
df[numerical_cols].plot(
    kind='box',
    figsize=(12, 5),
    subplots=True,
    layout=(1,3),
    flierprops=dict(
        marker='o',
        markerfacecolor='red',
        markersize=8
    )
)
plt.suptitle('Outlier Analysis')
plt.tight_layout()
plt.show()

print("    Outlier Analysis Done!")

# ============================================================
# STEP 6: CORRELATION + FEATURE SELECTION DECISION
# ============================================================

print("\n[5] Correlation Analysis...")

# Churn_num banavo - numerical correlation mate
temp_df = df.copy()
temp_df['Churn_num'] = temp_df['Churn'].map(
    {'No': 0, 'Yes': 1}
)

# ── Numerical Correlation ──────────────────────────────────
numeric_df = temp_df.select_dtypes(include='number')

# Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    center=0,
    square=True,
    linewidths=0.5
)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# Churn sathe sorted correlation
churn_corr = (
    numeric_df.corr()['Churn_num']
    .abs()
    .sort_values(ascending=False)
    .drop('Churn_num')
)

print("\n    Correlation with Churn (sorted):")
print(churn_corr.to_string())

print("\n    High Correlation (>0.1) - KEEP:")
print(churn_corr[churn_corr > 0.1].to_string())

print("\n    Low Correlation (<0.1) - DROP candidates:")
print(churn_corr[churn_corr < 0.1].to_string())

# ── Categorical Correlation ────────────────────────────────
print("\n    Categorical vs Churn (in %):")
cat_cols = df.select_dtypes(
    include='object'
).columns.drop('Churn')

for col in cat_cols:
    ct = pd.crosstab(
        df[col],
        df['Churn'],
        normalize='index'
    ).round(2)

    # Churn difference calculate karo
    ct['Diff'] = (ct['Yes'] - ct['Yes'].mean()).abs()
    print(f"\n  {col}:")
    print(ct.sort_values('Yes', ascending=False))

print("\n    Correlation Done!")

# ============================================================
# STEP 7: FEATURE ENGINEERING
# ============================================================

print("\n[6] Feature Engineering...")

df['tenure_group'] = pd.cut(
    df['tenure'],
    bins=[0, 12, 24, 48, 72],
    labels=['New', 'Regular', 'Loyal', 'Champion']
)

print(f"    Tenure Groups:")
print(df['tenure_group'].value_counts())
print("    Feature Engineering Done!")

# ============================================================
# STEP 8: FEATURE SELECTION
# ============================================================

print("\n[7] Feature Selection...")

# Correlation analysis + SHAP + Business logic
# based on output of above analysis:

drop_features = [
    'customerID',       # Unique ID - no value
    'gender',           # Corr ~0.008 - very low
    'StreamingTV',      # Corr ~0.03 - low
    'MultipleLines',    # Corr ~0.04 - low
    'PaperlessBilling', # Corr ~0.07 - low
]

df = df.drop(drop_features, axis=1)

print(f"    Dropped  : {drop_features}")
print(f"    Remaining: {df.shape[1]} columns")
print(f"    Columns  : {df.columns.tolist()}")
print("    Feature Selection Done!")

# ============================================================
# STEP 10: TRAIN/TEST SPLIT - PEHLA!
# ============================================================

y = df['Churn'].map({'No': 0, 'Yes': 1})
df = df.drop('Churn', axis=1)

x = df.copy()

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================================
# STEP 11: ENCODING - SPLIT PACHHI!
# ============================================================

# Binary - LabelEncoder
binary_cols = [
    'Partner', 'Dependents', 'PhoneService',
    'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport',
    'StreamingMovies'
]

encoders = {}
for col in binary_cols:
    le = LabelEncoder()
    # Fit SIRF train par!
    x_train[col] = le.fit_transform(
        x_train[col].astype(str)
    )
    # Transform SIRF test par!
    x_test[col] = le.transform(
        x_test[col].astype(str)
    )
    encoders[col] = le

# OneHot - get_dummies
multi_cols = [
    'InternetService',
    'Contract',
    'PaymentMethod',
    'tenure_group'
]

x_train = pd.get_dummies(
    x_train,
    columns=multi_cols,
    drop_first=False,
    dtype=int
)
x_test = pd.get_dummies(
    x_test,
    columns=multi_cols,
    drop_first=False,
    dtype=int
)

# Column alignment - test maa missing cols fix
x_test = x_test.reindex(
    columns=x_train.columns,
    fill_value=0
)

feature_names = list(x_train.columns)
print(f"    Features : {len(feature_names)}")
print("    Encoding Done!")

# ============================================================
# STEP 11: SMOTE
# ============================================================

print("\nBefore SMOTE:")
print(f" Churn=0 : {(y_train==0).sum()}")
print(f" Churn=1 : {(y_train==1).sum()}")

smote = SMOTE(random_state=42)

x_train_sm, y_train_sm = smote.fit_resample(
    x_train, y_train
)

print("\nAfter SMOTE:")
print(f"Churn=0 : {(y_train_sm==0).sum()}")
print(f"Churn=1 : {(y_train_sm==1).sum()}")
print(f"New Train Shape: {x_train_sm.shape}")
print("    SMOTE Done!")


models = {
    'Logistic Regression': LogisticRegression(
        random_state=42,
        max_iter=1000
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    'XGBoost': XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=42,
        eval_metric='logloss'
    )
}

result = {}
best_recall = 0
best_model = None
best_name = None

print("\n" + "="*50)
print("   MODEL COMPARISON TABLE")
print("="*50)

for name, model in models.items():

    # Train model on SMOTE-balanced data
    model.fit(x_train_sm, y_train_sm)

    # Predict on test data
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]

    # Calculate evaluation metrics
    acc    = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred)
    auc    = roc_auc_score(y_test, y_prob)

    result[name] = {
        'Accuracy' : round(acc*100, 2),
        'Precision' : round(precision, 3),
        'Recall'   : round(recall, 3),
        'F1 Score' : round(f1, 3),
        'AUC'      : round(auc, 3)
    }

    print(f"\n{name}:")
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  Precision : {precision:.3f}")
    print(f"  Recall   : {recall:.3f} ")
    print(f"  F1 Score : {f1:.3f}")
    print(f"  AUC      : {auc:.3f}")

    # Confusion Matrix visualization
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['No Churn', 'Churn']
    )
    disp.plot(cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.show()

    # Select best model based on Recall
    if recall > best_recall:
        best_recall = recall
        best_model  = model
        best_name   = name


print("\n" + "="*50)
print(f"  Best Model  : {best_name}")
print(f"  Best Recall : {best_recall:.3f}")
print("="*50)


# ============================================================
# STEP 9: CROSS VALIDATION
# Validate model performance using Stratified K-Fold
# ============================================================


print("\n" + "="*50)
print("   CROSS VALIDATION RESULTS")
print("="*50)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

best_cv_recall = 0
best_cv_model  = None
best_cv_name   = None

for name, model in models.items():
    cv_scores = cross_val_score(
        model,
        x_train_sm, y_train_sm,
        cv=cv,
        scoring='recall'
    )

    cv_mean = cv_scores.mean()

    print(f"\n{name}:")
    print(f"  CV Scores : {cv_scores.round(3)}")
    print(f"  Mean      : {cv_mean:.3f}")
    print(f"  Std       : {cv_scores.std():.3f}")

    result[name]['CV Mean'] = round(cv_mean, 3)
    result[name]['CV Std']  = round(cv_scores.std(), 3)

    # Track best model based on cross-validation
    if cv_mean > best_cv_recall:
        best_cv_recall = cv_mean
        best_cv_model  = model
        best_cv_name   = name

print(f"\nBest CV Model  : {best_cv_name}")
print(f"Best CV Recall : {best_cv_recall:.3f}")

# Use cross-validation best model for saving
best_model_saved = copy.deepcopy(best_cv_model)
best_name = best_cv_name

print("\nCross Validation Done!")


# ============================================================
# STEP 10: SAVE MODEL & ARTIFACTS
# Save model, encoders, features, and results
# ============================================================

os.makedirs('model', exist_ok=True)

# Save trained model
with open('model/churn_model.pkl', 'wb') as f:
    pickle.dump(best_model_saved, f)
print(f"Saved Model: {best_name}")

# Save encoders
with open('model/encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)

# Save feature names
with open('model/feature_names.pkl', 'wb') as f:
    pickle.dump(list(x_train.columns), f)

# Save results
with open('model/result.pkl', 'wb') as f:
    pickle.dump(result, f)

print("\nAll Models Saved!")
