# -*- coding: utf-8 -*-
"""
任务二：二手商品挂牌价预测（回归）
特征工程：原价、成色、已用月数、文本长度、类目 one-hot，
         并构造交互特征 原价×成色、原价×已用月数（刻画"原价 × 折旧率"的乘性结构）。
目标变换：log1p(price)，预测后用 expm1 还原（降低高价样本对损失的主导，改善低价商品 MAPE）。
模型：多元线性回归 / Ridge / Lasso（课程方法对比） + 类目平均折旧率基线
输出：模型文件、评估指标 JSON、预测-真实散点图与残差图
"""
import json
import os
import plot_style  # noqa: F401
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "secondhand_items.csv")
MODELS = os.path.join(BASE, "models")
RESULTS = os.path.join(BASE, "results")
FIGURES = os.path.join(BASE, "figures")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    挂牌价 ≈ 原价 × 折旧率(成色, 已用月数)，取对数后近似线性：
        log(price) ≈ log(原价) + f(成色) + g(已用月数) + 类目效应
    因此核心数值特征取 log1p(原价)，并保留成色、月数及其交互项。
    """
    X = pd.DataFrame({
        "log_orig": np.log1p(df["original_price"]),
        "condition": df["condition"],
        "months_used": df["months_used"],
        "cond_x_months": df["condition"] * df["months_used"],
        "text_len": (df["title"] + df["description"]).str.len(),
        "category": df["category"],
    })
    return X


def metrics(y_true, y_pred):
    y_pred = np.maximum(y_pred, 0)
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
        "R2": round(r2_score(y_true, y_pred), 4),
        "MAPE%": round(float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100), 2),
    }


def main():
    df = pd.read_csv(DATA)
    X = build_features(df)
    y_log = np.log1p(df["price"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.25, random_state=42)

    num_cols = ["log_orig", "condition", "months_used", "cond_x_months", "text_len"]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
    ])

    models = {
        "多元线性回归": LinearRegression(),
        "Ridge(alpha=1.0)": Ridge(alpha=1.0, random_state=42),
        "Lasso(alpha=0.005)": Lasso(alpha=0.005, random_state=42),
    }

    y_test_raw = np.expm1(y_test)
    results, trained = {}, {}
    for name, m in models.items():
        pipe = Pipeline([("pre", pre), ("reg", m)])
        pipe.fit(X_train, y_train)
        pred = np.expm1(pipe.predict(X_test))
        results[name] = metrics(y_test_raw, pred)
        trained[name] = pipe

    # 朴素基线：同类目平均折旧率估计（无学习，纯统计规则）
    train_df = X_train.copy()
    train_df["price"] = np.expm1(y_train)
    train_df["orig"] = np.expm1(train_df["log_orig"])
    cat_ratio = (train_df["price"] / train_df["orig"]).groupby(train_df["category"]).mean()
    base_pred = X_test.apply(lambda r: np.expm1(r["log_orig"]) * cat_ratio.get(r["category"], 0.45), axis=1)
    results["类目平均折旧率(基线)"] = metrics(y_test_raw, base_pred)

    # 预测-真实散点图 + 残差图（Ridge 主模型）
    best = trained["Ridge(alpha=1.0)"]
    pred = np.maximum(np.expm1(best.predict(X_test)), 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].scatter(y_test_raw, pred, alpha=0.45, s=18)
    lim = [0, max(y_test_raw.max(), pred.max()) * 1.05]
    axes[0].plot(lim, lim, "r--", lw=1)
    axes[0].set_xlabel("真实挂牌价（元）"); axes[0].set_ylabel("预测价（元）")
    axes[0].set_title("Ridge 回归：预测 vs 真实")
    resid = y_test_raw - pred
    axes[1].hist(resid, bins=40, color="#4C72B0", edgecolor="white")
    axes[1].axvline(0, color="r", ls="--", lw=1)
    axes[1].set_xlabel("残差（元）"); axes[1].set_ylabel("样本数")
    axes[1].set_title("残差分布")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES, "regression_scatter.png"), dpi=160)
    plt.close(fig)

    joblib.dump(best, os.path.join(MODELS, "regressor_ridge.joblib"))
    with open(os.path.join(RESULTS, "regressor_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
