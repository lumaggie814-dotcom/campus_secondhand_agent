# -*- coding: utf-8 -*-
"""
网页界面（Flask 单文件应用）
----------------------------
启动：python3 web_app.py  然后浏览器访问 http://127.0.0.1:5000
左侧为对话窗口，右侧实时展示 Agent 的处理过程（意图、抽取信息、
类目置信度、复核标记），便于演示 Agent 工作流。
"""
import json
from flask import Flask, request, jsonify, Response
from agent import CampusSecondhandAgent

app = Flask(__name__)
agent = CampusSecondhandAgent()

PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>校园二手交易智能助手</title>
<style>
:root { color-scheme: light; --ink:#17211c; --muted:#6e7b73; --line:#e5ebe6; --paper:#fffefa; --green:#246b4b; --green2:#174c36; --mint:#eaf4ed; --gold:#d6a35b; --shadow:0 18px 50px rgba(28,54,39,.08); }
* { box-sizing:border-box; margin:0; padding:0; }
body { min-height:100vh; color:var(--ink); background:radial-gradient(ellipse at 14% 0%,#edf5ea 0,transparent 34%),#f6f7f2; font-family:"PingFang SC","Microsoft YaHei",sans-serif; display:flex; flex-direction:column; }
header { padding:24px max(28px,calc((100vw - 1280px)/2)); display:flex; align-items:center; justify-content:space-between; gap:24px; border-bottom:1px solid rgba(42,84,58,.1); }
.brand { display:flex; align-items:center; gap:13px; } .brand-mark { width:42px;height:42px;border-radius:14px;background:var(--green);color:white;display:grid;place-items:center;font-size:21px;box-shadow:0 7px 18px #246b4b33; }
header h1 { font-size:18px; letter-spacing:.02em; font-weight:700; } header p { color:var(--muted);font-size:12px;margin-top:4px; }
.header-note { color:var(--green);background:#fff;border:1px solid var(--line);border-radius:999px;padding:9px 14px;font-size:12px;white-space:nowrap; }
main { width:min(1280px,100%);flex:1;min-height:0;margin:0 auto;padding:30px 28px 38px;display:grid;grid-template-columns:minmax(0,1.45fr) minmax(330px,.8fr);gap:20px; }
.panel { background:var(--paper);border:1px solid rgba(42,84,58,.1);border-radius:20px;box-shadow:var(--shadow);display:flex;flex-direction:column;min-height:590px;overflow:hidden; }
.panel-head { padding:20px 22px 16px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line); } .panel h2 { font-size:14px;font-weight:700; }
.panel-kicker { color:var(--muted);font-size:11px; } #chat { flex:1;min-height:240px;overflow-y:auto;padding:22px 22px 10px; }
.msg { margin-bottom:15px;display:flex; } .msg.user { justify-content:flex-end; } .bubble { max-width:82%;padding:12px 15px;border-radius:16px;font-size:13px;line-height:1.75;white-space:pre-wrap; }
.msg.user .bubble { background:var(--green);color:white;border-bottom-right-radius:5px; } .msg.bot .bubble { background:#f0f3ed;color:#27342c;border-bottom-left-radius:5px; }
.examples { padding:7px 22px 14px;display:flex;flex-wrap:wrap;gap:8px; } .examples span { font-size:11px;color:#3d654d;background:#f2f6ef;border:1px solid #e2ebdf;border-radius:999px;padding:7px 11px;cursor:pointer;transition:.18s; } .examples span:hover { background:var(--mint);border-color:#b8d2be;transform:translateY(-1px); }
#input-row { display:flex;gap:10px;padding:15px 20px 18px;border-top:1px solid var(--line);background:#fffefa; } #input { flex:1;min-width:0;border:1px solid #dce4dc;background:#fff;border-radius:12px;padding:13px 14px;font:inherit;font-size:13px;outline:none;transition:.2s; } #input:focus { border-color:#6c9a79;box-shadow:0 0 0 3px #246b4b16; }
button { background:var(--green);color:white;border:0;border-radius:12px;padding:0 22px;font-size:13px;font-weight:600;cursor:pointer;transition:.18s; } button:hover { background:var(--green2);transform:translateY(-1px); } button:disabled { opacity:.6;cursor:wait;transform:none; }
#proc { flex:1;overflow-y:auto;padding:18px 20px;font-size:12px; } .step { border:1px solid #e8eee7;border-left:3px solid #79a887;padding:12px 13px;margin-bottom:11px;background:#fff;border-radius:4px 12px 12px 4px;line-height:1.7;color:#405047; }
.step b { display:block;color:var(--green);font-size:11px;letter-spacing:.03em;margin-bottom:4px; } .warn { border-color:#f0e2c9;border-left-color:var(--gold);background:#fffaf1; } .warn b { color:#9a6d2d; }
.item { background:#fbfcf9;border:1px solid #e8eee7;border-radius:10px;padding:10px 11px;margin:8px 0 0; } .item .t { font-weight:650;font-size:12px;color:#26372c; } .item .m { color:var(--muted);font-size:11px;margin-top:3px; } .price { color:#a65337;font-weight:700; }
.conf-bar { height:5px;background:#e7eee7;border-radius:9px;margin-top:7px;overflow:hidden; } .conf-bar i { display:block;height:100%;background:linear-gradient(90deg,#78a987,var(--green));border-radius:9px; }
#detail-modal { position:fixed;inset:0;z-index:20;background:#14231db8;display:none;align-items:center;justify-content:center;padding:20px;backdrop-filter:blur(5px); }
#detail-modal.open { display:flex; } .detail-card { width:min(500px,100%);background:#fffefa;border-radius:20px;padding:24px;box-shadow:0 24px 80px #10251c44;position:relative; }
.detail-close { position:absolute;right:16px;top:14px;width:34px;height:34px;border-radius:50%;background:#eef3ed;color:#315541;font-size:20px;padding:0; }
.detail-tag { display:inline-block;background:var(--mint);color:var(--green);padding:5px 10px;border-radius:999px;font-size:11px;margin-bottom:12px; }
.detail-title { font-size:20px;line-height:1.5;margin:0 40px 8px 0; } .detail-price { color:#a65337;font-size:24px;font-weight:750;margin:12px 0; }
.detail-grid { display:grid;grid-template-columns:1fr 1fr;gap:9px;margin:16px 0; } .detail-fact { background:#f4f6f1;padding:11px;border-radius:10px;font-size:12px;color:var(--muted); }
.detail-fact b { display:block;color:var(--ink);font-size:13px;margin-top:4px; } .detail-desc { color:#536158;font-size:13px;line-height:1.8;border-top:1px solid var(--line);padding-top:14px; }
.seller-contact { margin-top:14px;padding:13px 14px;border:1px solid #dce9dc;background:#f3f8f1;border-radius:12px;color:#315541;font-size:12px;line-height:1.7; }
.seller-contact b { display:block;font-size:11px;color:#75857a;margin-bottom:3px; }
.detail-action { margin-top:18px;width:100%;height:44px; }
#empty-proc { color:#89968d;text-align:center;margin:auto;padding:50px 15px;font-size:12px;line-height:2; }
@media(max-width:800px) { header { padding:18px 18px;align-items:flex-start; } .header-note { display:none; } main { padding:18px 14px 26px;grid-template-columns:1fr; } .panel { min-height:480px; } #proc-panel { min-height:330px; } }
@media(max-width:480px) { header { padding:16px 14px; } header h1 { font-size:16px; } header p { max-width:260px;line-height:1.6; } main { gap:14px; } .panel { border-radius:16px;min-height:520px; } .panel-head { padding:16px; } #chat { padding:17px 15px 8px; } .examples { padding-left:15px;padding-right:15px; } #input-row { padding:12px; } button { padding:0 16px; } .bubble { max-width:90%; } }
</style>
</head>
<body>
<header>
  <div class="brand"><div class="brand-mark">集</div><div><h1>校园二手交易智能助手</h1><p>让闲置流转更简单，让每次选择更安心</p></div></div>
  <div class="header-note">校园闲置 · 智能推荐 · 安心交易</div>
</header>
<main>
  <div class="panel" id="chat-panel">
    <div class="panel-head"><h2>开始一场交易对话</h2><span class="panel-kicker">描述需求，助手帮你匹配</span></div>
    <div id="chat"><div class="msg bot"><div class="bubble">你好！我是校园二手交易智能助手。<br>想买二手，告诉我需求和预算；想卖闲置，告诉我物品、原价、成色和用了多久。</div></div></div>
    <div class="examples" id="examples"></div>
    <div id="input-row">
      <input id="input" placeholder="例如：想买个降噪耳机，预算1500元以内" autocomplete="off">
      <button onclick="send()">发送</button>
    </div>
  </div>
  <div class="panel" id="proc-panel">
    <div class="panel-head"><h2>智能处理过程</h2><span class="panel-kicker">每一步结果清晰可见</span></div>
    <div id="proc"><div id="empty-proc">发送一条消息后，这里会展示<br>意图识别 → 信息抽取 → 类目识别 → 检索/估价<br>的完整过程</div></div>
  </div>
</main>
<div id="detail-modal" role="dialog" aria-modal="true" aria-labelledby="detail-title" onclick="if(event.target===this)closeDetail()"><div class="detail-card"><button class="detail-close" aria-label="关闭" onclick="closeDetail()">×</button><div id="detail-content"></div></div></div>
<script>
const EXAMPLES = ["想买个降噪耳机，预算1500元以内", "求一辆自行车代步，最好500元以内",
  "想收本高数教材，带笔记的最好", "跑步时想听歌，求个不容易掉的装备",
  "想出一台iPad Air5，原价4399买的，九成新，用了10个月", "出个宿舍小电锅，原价89，八成新，用了半年"];
const ex = document.getElementById("examples");
EXAMPLES.forEach(t => { const s = document.createElement("span"); s.textContent = t;
  s.onclick = () => { document.getElementById("input").value = t; send(); }; ex.appendChild(s); });

function esc(s){ const d=document.createElement("div"); d.textContent=s; return d.innerHTML; }

function addMsg(role, text){
  const c = document.getElementById("chat");
  const m = document.createElement("div"); m.className = "msg " + role;
  m.innerHTML = '<div class="bubble">' + esc(text) + '</div>';
  c.appendChild(m); c.scrollTop = c.scrollHeight;
}

function renderProc(r){
  const el = document.getElementById("proc");
  if (r.status === "need_human" || r.status === "need_more_info") {
    el.innerHTML = '<div class="step warn"><b>无法继续 · 需要用户补充</b>' + esc(r.ask) + '</div>'; return;
  }
  const cls = r.classify, conf = cls.confidence;
  let h = '<div class="step"><b>① 意图识别</b>' + (r.intent === "buy" ? "买方（求购）" : "卖方（出售）") + '</div>';
  h += '<div class="step"><b>② 类目识别（机器学习）</b>类目：' + esc(cls.category) +
       (conf !== null && conf !== undefined
         ? '<br>置信度：' + conf + '<div class="conf-bar"><i style="width:' + Math.round(conf*100) + '%"></i></div>'
         : '<br>（来源：关键词规则）') + '</div>';
  if (cls.need_human) h += '<div class="step warn"><b>⚠ 低置信度复核</b>' + esc(cls.note) + '</div>';
  if (r.intent === "buy") {
    if (r.recommendations.length) {
      h += '<div class="step"><b>③ 检索工具（TF-IDF 相似度）</b>';
      r.recommendations.forEach((it, i) => {
        h += '<div class="item"><div class="t">' + (i+1) + '. ' + esc(it.title) + '</div>' +
             '<div class="m"><span class="price">' + it.price + ' 元</span> · ' + esc(it.condition) +
             ' · 相似度 ' + it.similarity + '</div><button class="detail-action" onclick="showDetail(' + JSON.stringify(it).replace(/"/g, '&quot;') + ')">查看商品详情</button></div>';
      });
      h += '</div>';
    } else h += '<div class="step warn"><b>③ 检索工具</b>未找到匹配商品，已登记需求（不强行推荐）</div>';
  } else {
    h += '<div class="step"><b>③ 价格评估（' + esc(r.model || '机器学习回归') + '）</b>建议挂牌价：<span class="price">' +
         Number(r.suggested_price).toFixed(1) + ' 元</span><br>建议区间：' + Number(r.price_range[0]).toFixed(1) + ' – ' + Number(r.price_range[1]).toFixed(1) + ' 元</div>' +
         '<div class="step"><b>④ 发布文案草稿</b><p id="listing-draft">' + esc(r.listing_draft) + '</p><button class="detail-action" onclick="copyListing()">复制发布文案</button></div>';
  }
  if (r.warning) h += '<div class="step warn"><b>⚠ 安全提示</b>' + esc(r.warning) + '</div>';
  el.innerHTML = h;
}
async function copyListing(){
  const text=document.getElementById('listing-draft')?.textContent||'';
  if(!text)return;
  try{await navigator.clipboard.writeText(text);event.currentTarget.textContent='已复制';}
  catch(_){const box=document.createElement('textarea');box.value=text;document.body.appendChild(box);box.select();document.execCommand('copy');box.remove();event.currentTarget.textContent='已复制';}
}

function showDetail(it){
  const modal=document.getElementById('detail-modal'), el=document.getElementById('detail-content');
  el.innerHTML='<span class="detail-tag">'+esc(it.category)+'</span><h2 class="detail-title" id="detail-title">'+esc(it.title)+'</h2>'+ 
    '<div class="detail-price">¥ '+Number(it.price).toFixed(2)+'</div><div class="detail-grid">'+
    '<div class="detail-fact">商品成色<b>'+esc(it.condition)+'</b></div><div class="detail-fact">原价参考<b>¥ '+Number(it.original_price).toFixed(2)+'</b></div>'+ 
    '<div class="detail-fact">使用时长<b>'+esc(String(it.months_used))+' 个月</b></div><div class="detail-fact">匹配度<b>'+Math.round(Number(it.similarity)*100)+'%</b></div></div>'+ 
    '<p class="detail-desc">'+esc(it.description||'卖家暂未填写更多描述。')+(it.seller_note?'<br><br>卖家说明：'+esc(it.seller_note):'')+'</p>'+ 
    '<div class="seller-contact"><b>卖家联系方式（演示）</b>'+esc(it.contact||'暂无联系方式')+'</div>';
  modal.classList.add('open');
}
function closeDetail(){document.getElementById('detail-modal').classList.remove('open');}
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeDetail();});

async function send(){
  const inp = document.getElementById("input");
  const text = inp.value.trim(); if (!text) return;
  addMsg("user", text); inp.value = "";
  const resp = await fetch("/api/chat", { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
  const data = await resp.json();
  addMsg("bot", data.reply); renderProc(data.raw);
}

document.getElementById("input").addEventListener("keydown", e => { if (e.key === "Enter") send(); });
</script>
</body>
</html>"""


def format_reply(r: dict) -> str:
    if r.get("status") in ("need_more_info", "need_human"):
        return r["ask"]
    cls = r["classify"]
    lines = [f"识别类目：{cls['category']}" + (f"（置信度 {cls['confidence']}）" if cls.get("confidence") else "")]
    if cls.get("need_human"):
        lines.append(f"⚠ {cls['note']}")
    if r["intent"] == "buy":
        if not r["recommendations"]:
            lines.append("暂时没有找到匹配的商品，已为您登记需求。")
        for i, it in enumerate(r["recommendations"], 1):
            lines.append(f"推荐{i}：{it['title']}｜{it['price']}元｜{it['condition']}")
    else:
        lines.append(f"建议挂牌 {r['suggested_price']} 元，合理区间 {r['price_range'][0]}-{r['price_range'][1]} 元")
        lines.append("发布文案草稿：" + r["listing_draft"])
    if r.get("warning"):
        lines.append("⚠ " + r["warning"])
    return "\n".join(lines)


@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.route("/api/chat", methods=["POST"])
def chat():
    text = (request.get_json(force=True) or {}).get("text", "").strip()
    if not text:
        return jsonify({"reply": "请输入内容。", "raw": {"status": "need_human", "ask": "请输入内容。"}})
    raw = agent.run(text)
    return jsonify({"reply": format_reply(raw), "raw": raw})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

