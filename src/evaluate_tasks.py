# -*- coding: utf-8 -*-
"""
端到端任务评估 + 消融实验
-------------------------
买方任务（162 条用户需求语料）：任务成功 = 最终类目正确 且 Top1 推荐属于真实类目
卖方任务（从商品库抽 40 条）：构造"想出X，原价Y，Z成新，用了N个月"输入，
  任务成功 = 最终类目正确 且 估价相对真实挂牌价误差 ≤ 20%
消融版本：
  完整 Agent：ML 分类 + Ridge 估价 + 检索排序
  A1 关闭 ML 分类（纯关键词规则）
  A2 关闭检索排序（不检索、按库内顺序取前 3，仅买方）
  A3 关闭 ML 估价（类目平均折旧率，仅卖方）
输出：results/task_eval.json、figures/task_eval.png、失败案例清单
"""
import json
import os
import plot_style  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from agent import CampusSecondhandAgent

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results")
FIGURES = os.path.join(BASE, "figures")
COND_TEXT = {5: "全新", 4: "九成新", 3: "八成新", 2: "六成新", 1: "较旧"}


def eval_buy(agent, queries):
    ok, human, no_match, fails = 0, 0, 0, []
    for _, row in queries.iterrows():
        r = agent.run(row["query"])
        if r.get("status") in ("need_more_info", "need_human"):
            fails.append({"query": row["query"], "true": row["true_category"], "原因": "意图未识别"})
            continue
        cls_ok = r["classify"]["category"] == row["true_category"]
        top_ok = bool(r["recommendations"]) and r["recommendations"][0]["category"] == row["true_category"]
        human += int(r["classify"].get("need_human", False))
        no_match += int(r.get("no_match", False))
        if cls_ok and top_ok:
            ok += 1
        else:
            fails.append({"query": row["query"], "true": row["true_category"],
                          "pred": r["classify"]["category"],
                          "conf": r["classify"].get("confidence"),
                          "top1": r["recommendations"][0]["category"] if r["recommendations"] else None})
    n = len(queries)
    return {"任务成功率": round(ok / n, 4), "人工复核触发率": round(human / n, 4),
            "无匹配率": round(no_match / n, 4), "n": n, "失败案例": fails[:12]}


def eval_sell(agent, items):
    ok, errs, fails = 0, [], []
    for _, row in items.iterrows():
        text = (f"想出{row['title']}，{row['description']}，原价{int(row['original_price'])}，"
                f"{COND_TEXT[row['condition']]}，用了{row['months_used']}个月")
        r = agent.run(text)
        if r.get("status") != "ok":
            fails.append({"title": row["title"], "原因": r.get("status")})
            continue
        cls_ok = r["classify"]["category"] == row["category"]
        rel_err = abs(r["suggested_price"] - row["price"]) / row["price"]
        errs.append(rel_err)
        if cls_ok and rel_err <= 0.20:
            ok += 1
        else:
            fails.append({"title": row["title"], "true": row["category"],
                          "pred": r["classify"]["category"], "rel_err": round(rel_err, 3)})
    n = len(items)
    return {"任务成功率": round(ok / n, 4), "平均相对误差": round(float(np.mean(errs)), 4),
            "n": n, "失败案例": fails[:12]}


def main():
    queries = pd.read_csv(os.path.join(BASE, "data", "user_queries.csv"))
    items = pd.read_csv(os.path.join(BASE, "data", "secondhand_items.csv"))
    sell_sample = items.sample(40, random_state=7)

    configs = {
        "完整Agent": dict(use_ml_classifier=True, use_ml_regressor=True, use_retrieval_ranking=True),
        "A1关闭ML分类": dict(use_ml_classifier=False, use_ml_regressor=True, use_retrieval_ranking=True),
        "A2关闭检索排序": dict(use_ml_classifier=True, use_ml_regressor=True, use_retrieval_ranking=False),
        "A3关闭ML估价": dict(use_ml_classifier=True, use_ml_regressor=False, use_retrieval_ranking=True),
    }
    results = {}
    for name, cfg in configs.items():
        agent = CampusSecondhandAgent(**cfg)
        results[name] = {"买方任务": eval_buy(agent, queries),
                         "卖方任务": eval_sell(agent, sell_sample)}

    brief = {k: {"买方成功率": v["买方任务"]["任务成功率"],
                 "卖方成功率": v["卖方任务"]["任务成功率"]} for k, v in results.items()}
    results["完整Agent_人工复核触发率"] = results["完整Agent"]["买方任务"]["人工复核触发率"]
    with open(os.path.join(RESULTS, "task_eval.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 对比图
    names = list(configs.keys())
    buy = [results[k]["买方任务"]["任务成功率"] for k in names]
    sell = [results[k]["卖方任务"]["任务成功率"] for k in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - 0.2, buy, 0.4, label="买方任务成功率")
    b2 = ax.bar(x + 0.2, sell, 0.4, label="卖方任务成功率")
    ax.bar_label(b1, fmt="%.2f", fontsize=9); ax.bar_label(b2, fmt="%.2f", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 1.1); ax.set_ylabel("任务成功率")
    ax.set_title("端到端任务评估与消融实验")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES, "task_eval.png"), dpi=160)
    plt.close(fig)
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    print("完整Agent 人工复核触发率:", results["完整Agent_人工复核触发率"])


if __name__ == "__main__":
    main()
