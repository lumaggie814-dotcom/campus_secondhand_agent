# -*- coding: utf-8 -*-
"""绘制 Agent 工作流示意图（报告图 1）。"""
import os
import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES = os.path.join(BASE, "figures")

fig, ax = plt.subplots(figsize=(12, 5.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")


def box(x, y, w, h, text, fc="#E8F0FE", ec="#4C72B0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, color="#555", lw=1.3))


box(0.2, 2.2, 1.5, 0.9, "用户输入\n（自然语言）", fc="#FFF3E0", ec="#E65100")
box(2.2, 2.2, 1.7, 0.9, "意图识别\n买/卖/转人工\n（规则）")
box(4.4, 2.2, 1.8, 0.9, "信息抽取\n预算/原价/成色/月数\n（规则）")
box(6.7, 2.2, 2.1, 0.9, "类目识别\nTF-IDF+逻辑回归\n（ML，含置信度）", fc="#E8F5E9", ec="#2E7D32")
box(9.3, 3.6, 2.4, 1.0, "买方流程\n检索工具 Top-K 推荐\n（TF-IDF 相似度+预算过滤）", fc="#E8F5E9", ec="#2E7D32")
box(9.3, 1.0, 2.4, 1.0, "卖方流程\nRidge 回归估价\n+发布文案草稿", fc="#E8F5E9", ec="#2E7D32")
box(6.7, 0.2, 2.1, 0.8, "低置信度/缺参数\n→ 规则复核或人工确认", fc="#FDECEA", ec="#C62828")
box(9.3, 2.35, 2.4, 0.8, "结果输出+安全提示\n（高价值当面验货）", fc="#FFF3E0", ec="#E65100")

arrow(1.7, 2.65, 2.2, 2.65)
arrow(3.9, 2.65, 4.4, 2.65)
arrow(6.2, 2.65, 6.7, 2.65)
arrow(8.8, 2.9, 9.3, 3.9)
arrow(8.8, 2.4, 9.3, 1.7)
arrow(7.75, 2.2, 7.75, 1.0)
arrow(10.5, 3.6, 10.5, 3.15)
arrow(10.5, 2.0, 10.5, 2.35)
ax.set_title("校园二手交易智能助手 Agent 工作流", fontsize=13)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES, "agent_pipeline.png"), dpi=160)
print("saved agent_pipeline.png")
