# -*- coding: utf-8 -*-
"""
任务一：商品类目识别（文本分类）
特征：jieba 分词 + TF-IDF（1-2 gram）
模型：逻辑回归（主模型） vs 多项朴素贝叶斯（课程基线） vs 关键词规则（简单基线）
评估：① 挂牌文本测试集（站内分布） ② 用户需求语料（Agent 真实输入，分布外泛化）
输出：模型文件、评估指标 JSON、混淆矩阵与 F1 对比图
"""
import json
import os
import plot_style  # noqa: F401  设置中文字体
import joblib
from text_utils import tokenizer
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score, ConfusionMatrixDisplay)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "secondhand_items.csv")
QUERIES = os.path.join(BASE, "data", "user_queries.csv")
MODELS = os.path.join(BASE, "models")
RESULTS = os.path.join(BASE, "results")
FIGURES = os.path.join(BASE, "figures")

from text_utils import STOPWORDS  # noqa: F401


# ---------- 关键词规则基线（Agent 中的兜底规则，作为对照） ----------
KEYWORDS = {
    "教材书籍": ["教材", "真题", "考研", "六级", "课本", "红宝书", "西瓜书", "习题", "书"],
    "数码电子": ["iPad", "耳机", "键盘", "鼠标", "笔记本", "Kindle", "手环", "硬盘", "手机", "平板", "电纸书"],
    "生活用品": ["电锅", "台灯", "床帘", "收纳", "洗衣", "书桌", "养生壶", "饭盒", "榨汁", "宿舍"],
    "服饰鞋包": ["外套", "鞋", "卫衣", "双肩包", "书包", "码", "牛仔"],
    "运动户外": ["球拍", "篮球", "瑜伽", "跳绳", "自行车", "帐篷", "哑铃", "轮滑", "运动"],
    "美妆护肤": ["精华", "面霜", "防晒", "眼影", "唇釉", "洗面奶", "眼霜", "修复"],
}


def rule_predict(text: str):
    """关键词规则预测；无任何命中时返回 None（交由调用方决定兜底策略）。"""
    best, best_score = None, 0
    for cat, kws in KEYWORDS.items():
        score = sum(1 for k in kws if k in text)
        if score > best_score:
            best, best_score = cat, score
    return best


def main():
    df = pd.read_csv(DATA)
    df["text"] = df["title"] + "。" + df["description"]
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25, random_state=42, stratify=df["category"])

    lr = Pipeline([
        ("tfidf", TfidfVectorizer(tokenizer=tokenizer, ngram_range=(1, 2), min_df=2)),
        ("clf", LogisticRegression(max_iter=1000, C=4.0, random_state=42)),
    ])
    nb = Pipeline([
        ("tfidf", TfidfVectorizer(tokenizer=tokenizer, ngram_range=(1, 2), min_df=2)),
        ("clf", MultinomialNB(alpha=0.5)),
    ])

    queries = pd.read_csv(QUERIES)
    results = {"挂牌文本测试集": {}, "用户需求语料(分布外)": {}}

    for name, model in [("逻辑回归(主模型)", lr), ("朴素贝叶斯(基线)", nb)]:
        model.fit(X_train, y_train)
        # ① 挂牌文本测试集
        pred = model.predict(X_test)
        results["挂牌文本测试集"][name] = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        }
        # ② 用户需求语料（分布外泛化），并按难度分组报告
        qpred = model.predict(queries["query"])
        results["用户需求语料(分布外)"][name] = {
            "accuracy": round(accuracy_score(queries["true_category"], qpred), 4),
            "macro_f1": round(f1_score(queries["true_category"], qpred, average="macro"), 4),
        }
        for diff in queries["difficulty"].unique():
            m = queries["difficulty"] == diff
            results["用户需求语料(分布外)"][name][f"accuracy_{diff}样本"] = round(
                accuracy_score(queries["true_category"][m], qpred[m]), 4)
        if name.startswith("逻辑回归"):
            results["挂牌文本测试集"][name]["report"] = classification_report(
                y_test, pred, output_dict=True, digits=3)
            results["用户需求语料(分布外)"][name]["report"] = classification_report(
                queries["true_category"], qpred, output_dict=True, digits=3)

    # 评估时规则无命中按多数类兜底，保证与 ML 可比
    rule_pred = [rule_predict(t) or "生活用品" for t in X_test]
    results["挂牌文本测试集"]["关键词规则(基线)"] = {
        "accuracy": round(accuracy_score(y_test, rule_pred), 4),
        "macro_f1": round(f1_score(y_test, rule_pred, average="macro"), 4),
    }
    qrule = np.array([rule_predict(t) or "生活用品" for t in queries["query"]])
    results["用户需求语料(分布外)"]["关键词规则(基线)"] = {
        "accuracy": round(accuracy_score(queries["true_category"], qrule), 4),
        "macro_f1": round(f1_score(queries["true_category"], qrule, average="macro"), 4),
    }
    for diff in queries["difficulty"].unique():
        m = (queries["difficulty"] == diff).values
        results["用户需求语料(分布外)"]["关键词规则(基线)"][f"accuracy_{diff}样本"] = round(
            accuracy_score(queries["true_category"][m], qrule[m]), 4)

    # 混淆矩阵（主模型，挂牌测试集）
    pred_lr = lr.predict(X_test)
    labels = sorted(df["category"].unique())
    cm = confusion_matrix(y_test, pred_lr, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("商品类目识别混淆矩阵（逻辑回归，挂牌文本测试集）")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES, "confusion_matrix.png"), dpi=160)
    plt.close(fig)

    # 模型 × 数据集 双维对比图
    model_names = ["逻辑回归", "朴素贝叶斯", "关键词规则"]
    keys = ["逻辑回归(主模型)", "朴素贝叶斯(基线)", "关键词规则(基线)"]
    listing = [results["挂牌文本测试集"][k]["accuracy"] for k in keys]
    query = [results["用户需求语料(分布外)"][k]["accuracy"] for k in keys]
    x = np.arange(len(model_names))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - 0.2, listing, 0.4, label="挂牌文本测试集")
    b2 = ax.bar(x + 0.2, query, 0.4, label="用户需求语料（分布外）")
    ax.bar_label(b1, fmt="%.3f", fontsize=9); ax.bar_label(b2, fmt="%.3f", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(model_names)
    ax.set_ylabel("准确率"); ax.set_ylim(0, 1.12)
    ax.set_title("类目识别：不同模型 × 不同输入分布")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES, "classifier_compare.png"), dpi=160)
    plt.close(fig)

    joblib.dump(lr, os.path.join(MODELS, "classifier_lr.joblib"))
    joblib.dump(nb, os.path.join(MODELS, "classifier_nb.joblib"))
    with open(os.path.join(RESULTS, "classifier_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 打印摘要
    brief = {ds: {m: {kk: vv for kk, vv in v.items() if kk != "report"}
                  for m, v in models.items()} for ds, models in results.items()}
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
