# Titanic Survival Prediction

## 概要

本プロジェクトでは、機械学習を用いてタイタニック乗客の生存予測を行い、モデル性能の比較と特徴量の影響について分析した。
KaggleのTitanicデータセットを用いて、前処理・特徴量エンジニアリング・モデル比較まで一貫して実施している。

---

## 使用データ

* Titanic Dataset（Kaggle）

---

## 手法

### 1. 前処理

* 欠損値補完

  * 数値：中央値
  * カテゴリ：最頻値
* カテゴリ変数のOne-Hot Encoding

---

### 2. 特徴量エンジニアリング

* FamilySize = SibSp + Parch
* IsAlone（単独乗船かどうか）

---

### 3. 使用モデル

* Logistic Regression
* Random Forest

PipelineとColumnTransformerを用いて、前処理とモデルを一体化した。

---

## 結果

### Logistic Regression

* Accuracy：0.80

### Random Forest

* Accuracy：0.82

Random ForestはLogistic Regressionと比較して精度が向上した（0.80 → 0.82）。

---

## 考察

ランダムフォレストの方が精度・再現率ともに高い結果となった。
これは特徴量間の非線形な関係を捉えられるためと考えられる。

また、生存（クラス1）の予測は死亡（クラス0）に比べて難しく、
データの分布や特徴量の影響が関係していると推測される。

---

## 今後の改善

* ハイパーパラメータチューニング（GridSearch）
* 他モデルの検討（XGBoostなど）
* 追加特徴量の作成（年齢×性別など）

---

## 使用技術

* Python
* pandas / numpy
* scikit-learn

---

## ディレクトリ構成

titanic-analysis/
├── titanic_model.py
├── README.md

---

## 学んだこと

* 前処理とモデルをPipelineで統合する重要性
* 特徴量エンジニアリングによる精度改善
* モデル比較の重要性
