# -*- coding: utf-8 -*-
"""
构建校园二手商品语料库（自建数据集）
---------------------------------
数据来源说明：本数据集为课程项目自建语料。类目体系、商品模板、价格水平
参考公开校园二手交易平台（闲鱼校园频道、校内论坛二手版块）的常见商品
类型与价格区间，由脚本按人工设计的模板 + 规则生成，并注入真实场景中
常见的噪声（口语化描述、信息缺失、跨类目歧义、错别字、非规范简称标题）。
未抓取任何真实用户的个人信息，无隐私与版权问题。

字段：
  item_id, category, title, description, original_price(原价),
  condition(1-5 成色), months_used(已用月数), price(挂牌价), seller_note
挂牌价生成规则： price = original_price * 折旧率(condition, months_used) * 类目系数 + 噪声

标题设计：约 70% 样本使用商品全称，30% 使用口语化简称/泛指（如"出耳机""闲置平板"），
以模拟真实挂牌标题不规范的情况，避免类目识别任务过于简单。
"""
import random
import pandas as pd

random.seed(42)

# 每个商品: (全称, 口语简称, 参考原价)
CATEGORIES = {
    "教材书籍": {
        "items": [
            ("高等数学（第七版）同济教材", "高数课本", 45), ("线性代数 同济第六版", "线代书", 32),
            ("大学物理 上下册", "大物教材", 60), ("C程序设计 谭浩强", "C语言书", 39),
            ("数据结构 严蔚敏", "数据结构课本", 42), ("操作系统概念 黑皮书", "操作系统书", 88),
            ("考研英语红宝书", "考研英语书", 55), ("六级真题详解", "六级真题", 30),
            ("机器学习 周志华 西瓜书", "西瓜书", 66), ("概率论与数理统计", "概率论课本", 35),
            ("宏观经济学 曼昆", "宏观经济学教材", 70), ("日语N2红宝书", "N2词汇书", 40),
        ],
        "desc_templates": [
            "九成新，就翻了前几章，笔记很少，{extra}",
            "考研买的，现在用不上了，{extra}",
            "期末复习用的，内有少量荧光笔标记，{extra}",
            "全新未拆封，买重了所以出掉，{extra}",
        ],
        "extras": ["送配套习题答案", "附赠整理好的思维导图", "可小刀", "图书馆门口面交", "打包多本可优惠"],
        "depreciation": 1.0,
        "generic_titles": ["出几本书", "闲置课本便宜出", "毕业清书", "二手书转让"],
    },
    "数码电子": {
        "items": [
            ("iPad Air 5 64G 星光色", "平板电脑", 4399), ("小米手环8", "运动手环", 249),
            ("罗技G304无线鼠标", "无线鼠标", 199), ("AirPods Pro 二代", "蓝牙耳机", 1899),
            ("机械键盘 87键 茶轴", "机械键盘", 329), ("联想小新Pro14 笔记本", "笔记本电脑", 5499),
            ("Kindle Paperwhite 5", "电纸书阅读器", 998), ("索尼WH-1000XM4 降噪耳机", "降噪耳机", 2299),
            ("闪迪1TB移动固态硬盘", "移动硬盘", 549), ("红米Note12 手机", "备用手机", 1199),
        ],
        "desc_templates": [
            "功能完好无拆修，电池健康{bat}%，{extra}",
            "去年双十一买的，保修期内，箱说齐全，{extra}",
            "轻度使用，外观有小划痕不影响使用，{extra}",
            "毕业出清，配件都在，{extra}",
        ],
        "extras": ["附原装充电器", "送保护壳贴膜", "支持当面验机", "发票还在", "可小刀"],
        "depreciation": 0.92,
        "generic_titles": ["出闲置数码", "自用的转卖", "毕业出电子闲置", "吃灰很久了出掉"],
    },
    "生活用品": {
        "items": [
            ("美的宿舍小电锅 1.2L", "小电锅", 89), ("小熊养生壶", "养生壶", 129),
            ("宜家勒斯达落地灯", "落地灯", 79), ("南极人宿舍床帘", "床帘", 59),
            ("得力桌面收纳架", "收纳架", 35), ("小米台灯1S", "台灯", 169),
            ("九阳便携榨汁杯", "榨汁杯", 99), ("苏泊尔保温饭盒", "保温饭盒", 69),
            ("宿舍折叠桌 床上书桌", "床上桌", 45), ("美的迷你洗衣机", "小洗衣机", 399),
        ],
        "desc_templates": [
            "搬宿舍带不走，功能正常，{extra}",
            "用了不到一学期，很新，{extra}",
            "宿舍神器，毕业了出，{extra}",
            "基本没用过，吃灰中，{extra}",
        ],
        "extras": ["自提优先", "可送到楼下", "打包出可便宜", "送收纳袋", "急出可刀"],
        "depreciation": 0.85,
        "generic_titles": ["宿舍好物闲置", "搬家出闲置", "生活用品打包出", "寝室闲置转让"],
    },
    "服饰鞋包": {
        "items": [
            ("优衣库摇粒绒外套 L码", "摇粒绒外套", 199), ("Nike空军一号 42码", "白色板鞋", 749),
            ("匡威1970s 帆布鞋", "帆布鞋", 469), ("北极狐双肩包", "双肩背包", 595),
            ("李宁卫衣 男款XL", "卫衣", 219), ("ZARA牛仔外套", "牛仔外套", 299),
            ("New Balance 530 运动鞋", "复古跑鞋", 659), ("jansport书包 黑色", "书包", 328),
        ],
        "desc_templates": [
            "只穿过两三次，尺码不合适，{extra}",
            "专柜购入，吊牌还在，{extra}",
            "九成新无瑕疵，{extra}",
            "闲置很久了，风格不适合自己，{extra}",
        ],
        "extras": ["可发细节图", "支持验货", "邮费自理", "换物也行", "诚心要可谈"],
        "depreciation": 0.82,
        "generic_titles": ["衣柜断舍离", "出闲置衣物", "尺码不合转让", "换季清衣柜"],
    },
    "运动户外": {
        "items": [
            ("尤尼克斯羽毛球拍", "羽毛球拍", 320), ("斯伯丁篮球 7号", "篮球", 139),
            ("迪卡侬瑜伽垫", "瑜伽垫", 79), ("Keep智能跳绳", "跳绳", 69),
            ("永久山地自行车", "山地车", 899), ("迪卡侬帐篷 2人", "露营帐篷", 249),
            ("哑铃一对 10kg", "哑铃", 120), ("轮滑鞋 39码", "轮滑鞋", 260),
        ],
        "desc_templates": [
            "体育课买的，课程结束了出，{extra}",
            "社团活动用的，现在退社了，{extra}",
            "成色不错，正常使用痕迹，{extra}",
            "买的时候一时兴起，基本没玩，{extra}",
        ],
        "extras": ["送球包", "体育馆门口面交", "可试骑", "配件齐全", "可小刀"],
        "depreciation": 0.85,
        "generic_titles": ["体育用品闲置", "出运动装备", "器材转让", "退社出装备"],
    },
    "美妆护肤": {
        "items": [
            ("雅诗兰黛小棕瓶精华 50ml", "精华液", 850), ("理肤泉B5修复霜", "修复霜", 119),
            ("安耐晒小金瓶防晒", "防晒霜", 228), ("完美日记眼影盘", "眼影盘", 89),
            ("珂润面霜", "保湿面霜", 158), ("3ce唇釉", "唇釉", 110),
            ("芙丽芳丝洗面奶", "洗面奶", 150), ("欧莱雅紫熨斗眼霜", "眼霜", 269),
        ],
        "desc_templates": [
            "囤货太多了，全新未开封，{extra}",
            "免税店购入，保真，{extra}",
            "用过一次发现不适合肤质，{extra}",
            "官旗买的，有小样赠送记录，{extra}",
        ],
        "extras": ["保质期到27年", "支持验货", "有购买记录", "包邮", "不退不换"],
        "depreciation": 0.78,
        "generic_titles": ["囤货太多出", "护肤品闲置", "化妆品断舍离", "买多了转让"],
    },
}

CONDITIONS = {
    5: "全新未拆封", 4: "九成新", 3: "八成新有使用痕迹", 2: "六成新明显使用痕迹", 1: "较旧但可用",
}


def depreciation_rate(condition: int, months: int, cat_coef: float) -> float:
    """成色越高、使用时间越短，保值率越高。"""
    base = {5: 0.82, 4: 0.62, 3: 0.45, 2: 0.30, 1: 0.18}[condition]
    time_decay = max(0.55, 1.0 - 0.015 * months)  # 每月约贬 1.5%，下限 0.55
    return base * time_decay * cat_coef


def make_title(full: str, short: str, cfg: dict) -> str:
    r = random.random()
    if r < 0.70:
        return full                       # 规范全称
    elif r < 0.88:
        return random.choice([f"出{short}", f"闲置{short}", f"自用{short}转卖", f"{short}便宜出"])
    else:
        return random.choice(cfg["generic_titles"])   # 不含商品名的泛指标题（最难）


def build_dataset(n_target: int = 1260) -> pd.DataFrame:
    rows = []
    cats = list(CATEGORIES.keys())
    per_cat = n_target // len(cats)
    iid = 0
    for cat in cats:
        cfg = CATEGORIES[cat]
        for _ in range(per_cat):
            full, short, orig = random.choice(cfg["items"])
            # 原价带一定个体波动（不同容量/配置/购入渠道）
            orig_price = round(orig * random.uniform(0.9, 1.15), 2)
            condition = random.choices([5, 4, 3, 2, 1], weights=[12, 35, 30, 16, 7])[0]
            months = int(random.expovariate(1 / 14)) % 48
            desc = random.choice(cfg["desc_templates"]).format(
                extra=random.choice(cfg["extras"]), bat=random.randint(80, 99))
            # 约 8% 样本借用其他类目的描述模板（模拟卖家复制通用文案，制造真实混淆）
            if random.random() < 0.08:
                other_cfg = CATEGORIES[random.choice([c for c in cats if c != cat])]
                desc = random.choice(other_cfg["desc_templates"]).format(
                    extra=random.choice(cfg["extras"]), bat=random.randint(80, 99))
            seller_note = random.choice(cfg["extras"])
            title = make_title(full, short, cfg)
            # ---- 注入真实噪声（约 18% 样本）----
            r = random.random()
            if r < 0.07:
                desc = desc.replace("全新", "全薪").replace("面交", "面基")  # 口语化/错别字
            elif r < 0.12:
                desc = random.choice(["出闲置", "毕业了便宜出", "看图", "诚心出"])  # 信息极简
            elif r < 0.18:
                other = random.choice([c for c in cats if c != cat])          # 跨类目歧义
                desc += "，另外还有" + random.choice(CATEGORIES[other]["items"])[0][:4] + "也出"
            rate = depreciation_rate(condition, months, cfg["depreciation"])
            price = round(max(5.0, orig_price * rate * random.uniform(0.9, 1.12)), 2)
            rows.append({
                "item_id": iid, "category": cat, "title": title,
                "description": desc, "original_price": orig_price,
                "condition": condition, "condition_text": CONDITIONS[condition],
                "months_used": months, "price": price, "seller_note": seller_note,
            })
            iid += 1
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def build_user_queries() -> pd.DataFrame:
    """
    构造"用户需求语料"（Agent 买/卖场景的输入）：
    自然语言、不含标准商品名，用于评估类目识别在真实 Agent 输入上的泛化能力。
    """
    templates = {
        "教材书籍": [
            "想找本复习{sub}用的书", "收一本{sub}教材，最好带笔记",
            "考研党求{sub}资料", "期末了想收{sub}的课本和习题",
        ],
        "数码电子": [
            "想买个{dev}，预算有限", "收个二手{dev}，要求功能正常",
            "求一个上课记笔记用的{dev}", "想要个{dev}，能当面验货最好",
        ],
        "生活用品": [
            "宿舍想添个{life}", "求一个{life}，南区自提",
            "刚搬宿舍，想收个{life}", "想买{life}，希望成色新一点",
        ],
        "服饰鞋包": [
            "想收件{clo}，L码左右", "求一双{clo}，42码",
            "换季了想买件{clo}", "收个{clo}，希望没明显瑕疵",
        ],
        "运动户外": [
            "想买个{spo}锻炼身体", "体育课要用了，收个{spo}",
            "周末想出去玩，求{spo}", "收{spo}，成色别太旧",
        ],
        "美妆护肤": [
            "想收一瓶{bea}，要保真", "求{bea}，最好有购买记录",
            "想买{bea}，全新未拆封的优先", "皮肤敏感，想试试{bea}",
        ],
    }
    fillers = {
        "sub": ["高数", "线代", "大物", "六级", "概率论", "操作系统"],
        "dev": ["耳机", "平板", "键盘", "手环", "移动硬盘", "电纸书"],
        "life": ["小电锅", "台灯", "床帘", "收纳架", "榨汁杯", "床上桌"],
        "clo": ["外套", "卫衣", "运动鞋", "双肩包", "帆布鞋", "牛仔外套"],
        "spo": ["羽毛球拍", "篮球", "瑜伽垫", "自行车", "跳绳", "帐篷"],
        "bea": ["精华", "面霜", "防晒", "洗面奶", "眼霜", "唇釉"],
    }
    key_map = {"教材书籍": "sub", "数码电子": "dev", "生活用品": "life",
               "服饰鞋包": "clo", "运动户外": "spo", "美妆护肤": "bea"}
    # 困难样本：不含类目关键词、以使用场景描述的需求（考察真正泛化能力）
    hard_queries = {
        "教材书籍": ["转专业成功了，求计科大一开始的全套资料", "下学期想提前自学，收点入门读物",
                   "图书馆借不到，谁有翻印版的复习册子"],
        "数码电子": ["跑步时想听歌，求个不容易掉的装备", "晚上躺床上看小说怕伤眼，有合适的设备吗",
                   "桌面线太多了，想换个无线的输入设备"],
        "生活用品": ["冬天想窝在被窝里写作业，求个能放床上的桌子", "宿舍限电，想收个小功率的烧水工具",
                   "东西太多放不下，求个能挂墙上的收纳"],
        "服饰鞋包": ["下周有面试，想收套正式点的穿搭", "脚长26厘米左右，求双百搭的鞋子",
                   "上课书太多，想换个能装的大包"],
        "运动户外": "想减肥，收点能在寝室练的器材;天气好了想约人打球，求个装备;想周末去公园野餐露营，缺个能躺的".split(";"),
        "美妆护肤": ["最近熬夜长痘，想收点修护维稳的", "军训快到了，求个防晒黑的",
                   "嘴唇总起皮，想试试滋润型的彩妆"],
    }
    rows, qid = [], 0
    for cat, tmpls in templates.items():
        for t in tmpls:
            for f in fillers[key_map[cat]]:
                rows.append({"query_id": qid, "query": t.format(**{key_map[cat]: f}),
                             "true_category": cat, "difficulty": "普通"})
                qid += 1
    for cat, qs in hard_queries.items():
        for t in qs:
            rows.append({"query_id": qid, "query": t, "true_category": cat, "difficulty": "困难"})
            qid += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_dataset()
    df.to_csv("../data/secondhand_items.csv", index=False, encoding="utf-8-sig")
    q = build_user_queries()
    q.to_csv("../data/user_queries.csv", index=False, encoding="utf-8-sig")
    print(f"商品语料 {len(df)} 条；用户需求语料 {len(q)} 条")
    print(df["category"].value_counts().to_dict())
