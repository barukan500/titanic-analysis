# %%
import pandas as pd
import numpy as np

# %%
# データ読み込み
df = pd.read_csv("train.csv")

# %%
# ===== 特徴量エンジニアリング =====
# 家族人数
df["FamilySize"] = df["SibSp"] + df["Parch"]

# 一人かどうか
df["IsAlone"] = (df["FamilySize"] == 0).astype(int)

# %%
# ===== 使用カラム =====
num_cols = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
cat_cols = ["Sex", "Embarked", "Pclass"]

# %%
# ===== 前処理 =====
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# 数値
num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# カテゴリ
cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# 結合
preprocessor = ColumnTransformer([
    ("num", num_transformer, num_cols),
    ("cat", cat_transformer, cat_cols)
])

# %%
# ===== データ分割 =====
from sklearn.model_selection import train_test_split

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# %%
# ===== モデル①：ロジスティック回帰 =====
from sklearn.linear_model import LogisticRegression

model_lr = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model_lr.fit(X_train, y_train)
pred_lr = model_lr.predict(X_test)

# %%
# ===== モデル②：ランダムフォレスト =====
from sklearn.ensemble import RandomForestClassifier

model_rf = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

model_rf.fit(X_train, y_train)
pred_rf = model_rf.predict(X_test)

# %%
# ===== 評価 =====
from sklearn.metrics import accuracy_score, classification_report

print("=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, pred_lr))
print(classification_report(y_test, pred_lr))

print("\n=== Random Forest ===")
print("Accuracy:", accuracy_score(y_test, pred_rf))
print(classification_report(y_test, pred_rf))