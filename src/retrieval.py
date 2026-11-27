# -*- coding: utf-8 -*-
"""
工具：商品库检索（Agent 可调用的数据连接组件）
基于 TF-IDF 余弦相似度在类目范围内检索，支持预算过滤与全库回退。
"""
import os
import jieba
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "secondhand_items.csv")


def _tok(text: str):
    return [w for w in jieba.lcut(text) if len(w.strip()) > 1]


class ItemRetriever:
    """校园二手商品检索工具。输入自然语言需求，输出排序后的候选商品。"""

    def __init__(self, data_path: str = DATA):
        self.df = pd.read_csv(data_path)
        self.df["text"] = self.df["title"] + "。" + df_safe(self.df["description"])
        self.vectorizer = TfidfVectorizer(tokenizer=_tok, ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.df["text"])

    def search(self, query: str, category: str = None, budget: float = None, top_k: int = 3):
        """返回 [(row_dict, score)]；category 限定类目，budget 过滤超价商品。"""
        cand = self.df
        if category:
            cand = cand[cand["category"] == category]
        if budget is not None:
            filtered = cand[cand["price"] <= budget]
            if len(filtered) > 0:
                cand = filtered
        if len(cand) == 0:                       # 失败处理：类目内无结果，回退全库
            cand = self.df if not budget else self.df[self.df["price"] <= budget]
        if len(cand) == 0:
            return []
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix[cand.index.values])[0]
        top_idx = sims.argsort()[::-1][:top_k]
        return [(cand.iloc[i].to_dict(), float(sims[i])) for i in top_idx]


def df_safe(s: pd.Series) -> pd.Series:
    return s.fillna("")


if __name__ == "__main__":
    r = ItemRetriever()
    for item, score in r.search("想买副降噪耳机复习用", category="数码电子", budget=1500):
        print(round(score, 3), item["title"], item["price"], "元")
