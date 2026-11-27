# -*- coding: utf-8 -*-
"""
校园二手交易智能助手 Agent
--------------------------
工作流（对应报告图 1）：
  1. 意图识别（规则）：买 / 卖 / 无法判断（转人工追问）
  2. 信息抽取（规则）：预算、原价、成色、已用月数
  3. 类目识别（ML：TF-IDF + 逻辑回归，含置信度）；
     低置信度时启用关键词规则复核，仍不一致则标记"需人工确认"
  4a. 买方流程：检索工具（TF-IDF 相似度 + 预算过滤 + 全库回退）→ Top-K 推荐
  4b. 卖方流程：价格评估（ML：Ridge 回归，log 目标 + 交互特征）→ 建议挂牌区间 → 发布文案草稿
  5. 失败与安全处理：缺参数追问、估价偏离提示、高价值商品提醒当面验货
"""
import os
import re
import json
import joblib
import numpy as np
import pandas as pd
from retrieval import ItemRetriever
from train_classifier import rule_predict, KEYWORDS

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

CONF_THRESHOLD = 0.55      # 类目识别置信度阈值，低于则规则复核
HIGH_VALUE = 1000          # 高价值提醒阈值（元）

CONDITION_MAP = {"全新": 5, "九成新": 4, "9成新": 4, "八成新": 3, "8成新": 3,
                 "六成新": 2, "6成新": 2, "较旧": 1}
CONDITION_LABEL = {5: "全新", 4: "九成新", 3: "八成新", 2: "六成新", 1: "较旧"}


class CampusSecondhandAgent:
    def __init__(self, use_ml_classifier: bool = True, use_ml_regressor: bool = True,
                 use_retrieval_ranking: bool = True):
        """开关用于消融实验：可分别关闭 ML 分类器、ML 估价、检索排序。"""
        self.use_ml_classifier = use_ml_classifier
        self.use_ml_regressor = use_ml_regressor
        self.use_retrieval_ranking = use_retrieval_ranking
        self.clf = joblib.load(os.path.join(MODELS, "classifier_lr.joblib")) if use_ml_classifier else None
        self.reg = joblib.load(os.path.join(MODELS, "regressor_ridge.joblib")) if use_ml_regressor else None
        self.retriever = ItemRetriever()
        # 消融用：类目平均折旧率（无学习基线）
        df = self.retriever.df
        self.cat_ratio = (df["price"] / df["original_price"]).groupby(df["category"]).mean().to_dict()

    # ---------- 步骤 1：意图识别 ----------
    def detect_intent(self, text: str) -> str:
        buy_kw = ["想买", "收", "求", "有没有", "想收", "想要", "想找", "想淘"]
        sell_kw = ["想出", "想卖", "转卖", "出闲置", "转让", "帮我卖", "估价",
                   "出个", "出一", "出部", "出掉", "卖了"]
        if any(k in text for k in sell_kw):
            return "sell"
        if any(k in text for k in buy_kw):
            return "buy"
        return "unknown"

    # ---------- 步骤 2：信息抽取 ----------
    def extract_info(self, text: str) -> dict:
        info = {}
        m = re.search(r"预算\D{0,4}(\d{2,6})", text) or re.search(r"(\d{2,6})\s*元以内", text)
        if m:
            info["budget"] = float(m.group(1))
        m = re.search(r"(?:原价|买成|购入价|买的时候|当时买)(?:是|为|大约|约)?\s*(\d{1,6}(?:\.\d{1,2})?)\s*(?:元|块)?", text)
        if m:
            info["original_price"] = float(m.group(1))
        for k, v in sorted(CONDITION_MAP.items(), key=lambda x: len(x[0]), reverse=True):
            if k in text:
                info["condition"] = v
                info["condition_text"] = CONDITION_LABEL.get(v, k)
                break
        m = re.search(r"(?:用了|使用了|用)\s*(\d{1,3})\s*(?:个)?月", text) or re.search(r"(\d{1,3})\s*个月", text)
        if m:
            info["months"] = int(m.group(1))
        elif "半年" in text:
            info["months"] = 6
        elif re.search(r"一年|1年", text):
            info["months"] = 12
        elif re.search(r"两年|2年", text):
            info["months"] = 24
        return info

    # ---------- 步骤 3：类目识别（ML 主判 + 规则复核） ----------
    def classify(self, text: str) -> dict:
        if self.use_ml_classifier:
            proba = self.clf.predict_proba([text])[0]
            idx = int(np.argmax(proba))
            ml_cat, conf = self.clf.classes_[idx], float(proba[idx])
            result = {"category": ml_cat, "confidence": round(conf, 3), "source": "ml"}
            if conf < CONF_THRESHOLD:                       # 低置信度：规则复核
                rule_cat = rule_predict(text)
                result["rule_check"] = rule_cat
                if rule_cat is None:
                    result["note"] = "ML 低置信度且规则无关键词命中，保留 ML 结果，需人工确认"
                    result["need_human"] = True
                elif rule_cat == ml_cat:
                    result["note"] = "ML 低置信度，规则复核一致，采纳但提示人工确认"
                    result["need_human"] = True
                else:
                    result["category"] = rule_cat            # 不一致：采纳规则并建议人工确认
                    result["note"] = f"ML 低置信度且与规则({rule_cat})不一致，按规则兜底，需人工确认"
                    result["need_human"] = True
            else:
                result["need_human"] = False
            return result
        # 消融：纯规则
        return {"category": rule_predict(text), "confidence": None,
                "source": "rule", "need_human": False}

    # ---------- 步骤 4a：买方流程 ----------
    def handle_buy(self, text: str, info: dict) -> dict:
        cls = self.classify(text)
        results = self.retriever.search(
            text, category=cls["category"] if self.use_retrieval_ranking else None,
            budget=info.get("budget"), top_k=3)
        if not self.use_retrieval_ranking:      # 消融：不排序，按库内原顺序取前 3
            df = self.retriever.df
            if info.get("budget"):
                df = df[df["price"] <= info["budget"]]
            results = [(r.to_dict(), 0.0) for _, r in df.head(3).iterrows()]
        # 失败处理：最高相似度过低视为无匹配，不强行推荐
        no_match = bool(results) and max(sc for _, sc in results) < 0.05
        if no_match:
            results = []
        return {
            "intent": "buy", "classify": cls,
            "recommendations": [
                {"item_id": int(it["item_id"]), "title": it["title"], "description": it.get("description", ""),
                 "price": float(it["price"]), "original_price": float(it["original_price"]),
                 "condition": it["condition_text"], "months_used": int(it["months_used"]),
                 "seller_note": it.get("seller_note", ""),
                 "contact": f"演示卖家账号：seller_{int(it['item_id']):04d}（模拟信息，非真实联系方式）",
                 "category": it["category"], "similarity": round(sc, 3)}
                for it, sc in results],
            "warning": "含高价值商品，建议当面验货" if any(it["price"] >= HIGH_VALUE for it, _ in results) else None,
            "no_match": no_match,
        }

    # ---------- 步骤 4b：卖方流程 ----------
    def handle_sell(self, text: str, info: dict) -> dict:
        cls = self.classify(text)
        missing = [k for k in ("original_price", "condition") if k not in info]
        if missing:
            return {"intent": "sell", "classify": cls, "status": "need_more_info",
                    "ask": "为了准确估价，请补充：" + "、".join(
                        "原价" if k == "original_price" else "成色（全新/九成新/八成新…）" for k in missing)}
        if info["original_price"] <= 0 or info["original_price"] > 1000000:
            return {"intent": "sell", "classify": cls, "status": "need_more_info",
                    "ask": "原价需要是大于 0 且合理的金额，请重新提供，例如：原价 399 元。"}
        months = info.get("months", 12)
        if months < 0 or months > 240:
            return {"intent": "sell", "classify": cls, "status": "need_more_info",
                    "ask": "使用时长请提供 0–240 个月内的数值，例如：用了 8 个月。"}
        if self.use_ml_regressor:
            X = pd.DataFrame([{
                "log_orig": np.log1p(info["original_price"]),
                "condition": info["condition"], "months_used": months,
                "cond_x_months": info["condition"] * months,
                "text_len": len(text), "category": cls["category"]}])
            pred = float(np.expm1(self.reg.predict(X)[0]))
            model_name = "Ridge 回归"
        else:                                    # 消融：类目平均折旧率
            pred = info["original_price"] * self.cat_ratio.get(cls["category"], 0.45)
            model_name = "类目平均折旧率"
        pred = max(pred, 5.0)
        low, high = round(pred * 0.88, 1), round(pred * 1.12, 1)
        item_title = re.sub(r"(?:原价|买成|购入价|用了|使用了|用)\s*\d+(?:\.\d+)?\s*(?:元|块|个月)?", "", text)
        for marker in ("想出", "想卖", "出闲置", "转卖", "转让", "帮我卖", "出个", "出一台", "出一部", "出一本", "出售"):
            item_title = item_title.replace(marker, "")
        item_title = re.sub(r"(?:全新|九成新|9成新|八成新|8成新|六成新|6成新|较旧|半年|一年|两年|1年|2年)", "", item_title)
        item_title = re.sub(r"(?:买的|购买的|原价|价格)", "", item_title)
        item_title = re.sub(r"[，,。；;：:｜|]", " ", item_title).strip() or "校园闲置物品"
        out = {
            "intent": "sell", "classify": cls, "status": "ok", "model": model_name,
            "suggested_price": round(pred, 1), "price_range": [low, high],
            "listing_draft": (f"【{cls['category']}】{item_title[:30]}｜原价 {info['original_price']:g} 元｜"
                              f"{info.get('condition_text', CONDITION_LABEL.get(info['condition'], '未注明'))}｜"
                              f"用了约 {months} 个月｜建议售价 {low}-{high} 元，可小刀，校内面交。"),
        }
        if pred >= HIGH_VALUE:
            out["warning"] = "估价较高，建议保留购买凭证、面交验货，谨防诈骗"
        return out

    # ---------- 总入口 ----------
    def run(self, text: str) -> dict:
        intent = self.detect_intent(text)
        if intent == "unknown":
            return {"intent": "unknown", "status": "need_human",
                    "ask": "我没看懂您的需求。请问您是想【买】二手物品，还是想【卖】闲置？"}
        info = self.extract_info(text)
        return self.handle_buy(text, info) if intent == "buy" else self.handle_sell(text, info)


DEMO_CASES = [
    "想买个降噪耳机，预算1500元以内，复习周用",
    "求一辆自行车代步，最好500元以内",
    "想收本高数教材，带笔记的最好",
    "跑步时想听歌，求个不容易掉的装备",
    "想出一台iPad Air5，原价4399买的，九成新，用了10个月",
    "出个宿舍小电锅，原价89，八成新，用了半年",
    "在吗",
]


def format_reply(r: dict) -> str:
    lines = []
    if r.get("status") in ("need_more_info", "need_human"):
        return "Agent：" + r["ask"]
    cls = r["classify"]
    src = {"ml": "机器学习模型", "rule": "关键词规则"}[cls["source"]]
    conf = f"（置信度 {cls['confidence']}，来源：{src}）" if cls.get("confidence") else f"（来源：{src}）"
    lines.append(f"→ 识别类目：{cls['category']}{conf}")
    if cls.get("need_human"):
        lines.append(f"  ⚠ {cls['note']}")
    if r["intent"] == "buy":
        if not r["recommendations"]:
            lines.append("→ 抱歉，暂时没有符合条件的商品，已为您登记需求。")
        for i, it in enumerate(r["recommendations"], 1):
            lines.append(f"  推荐{i}：{it['title']}｜{it['price']}元｜{it['condition']}｜相似度 {it['similarity']}")
        if r.get("warning"):
            lines.append("  ⚠ " + r["warning"])
    else:
        lines.append(f"→ 估价结果（{r['model']}）：建议挂牌 {r['suggested_price']} 元，"
                     f"合理区间 {r['price_range'][0]}-{r['price_range'][1]} 元")
        lines.append("→ 发布文案草稿：" + r["listing_draft"])
        if r.get("warning"):
            lines.append("  ⚠ " + r["warning"])
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    agent = CampusSecondhandAgent()
    if "--demo" in sys.argv:
        transcript = []
        for q in DEMO_CASES:
            reply = agent.run(q)
            block = f"用户：{q}\n{format_reply(reply)}"
            print(block + "\n" + "-" * 60)
            transcript.append(block)
        with open(os.path.join(BASE, "results", "demo_transcript.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(transcript))
    else:
        print("校园二手交易智能助手（输入 q 退出）")
        while True:
            q = input("您：").strip()
            if q.lower() in ("q", "quit", "退出"):
                break
            print(format_reply(agent.run(q)))
