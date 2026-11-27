# -*- coding: utf-8 -*-
"""共享文本处理工具：分词器（供训练与模型加载共同引用，保证 joblib 可反序列化）。"""
import jieba

STOPWORDS = set("的 了 在 是 我 有 和 就 不 也 很 都 还 与 及 或 一个 没有 现在 因为 所以 但是 可以 这个 那个 出 闲置 诚心".split())


def tokenizer(text: str):
    return [w for w in jieba.lcut(text) if len(w.strip()) > 1 and w not in STOPWORDS]
