# -*- coding: utf-8 -*-
"""
统一 matplotlib 中文字体与负号显示。
环境中的 Noto Sans CJK 以 .ttc 合集形式存在，matplotlib 无法直接注册，
这里用 fontTools 从 ttc 中提取 SC 字面到本地缓存文件后再注册。
"""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

_TTC = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_noto_sc.ttf")
_FONT_NAME = "Noto Sans CJK SC"


def _ensure_font():
    registered = {f.name for f in fm.fontManager.ttflist}
    if _FONT_NAME in registered:
        return
    try:
        if not os.path.exists(_CACHE):
            from fontTools.ttLib import TTFont
            for i in range(12):
                try:
                    f = TTFont(_TTC, fontNumber=i)
                except Exception:
                    break
                name = f["name"].getDebugName(4) or ""
                if "CJK SC" in name:
                    f.save(_CACHE)
                    break
        if os.path.exists(_CACHE):
            fm.fontManager.addfont(_CACHE)
    except Exception:
        pass  # 字体不可用时退化为默认字体，不影响计算流程


_ensure_font()
plt.rcParams["font.family"] = [_FONT_NAME, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
