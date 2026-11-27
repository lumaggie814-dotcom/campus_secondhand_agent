# 校园二手交易智能助手

GitHub 仓库：https://github.com/lumaggie814-dotcom/campus_secondhand_agent

《机器学习》课程期末项目的可运行原型。系统将自然语言需求路由到买方检索或卖方估价流程，使用 TF-IDF 与逻辑回归进行商品类目识别，使用 Ridge 回归预测挂牌价，并用 TF-IDF 余弦相似度检索模拟商品库。

## 环境

- Windows 10/11
- Python 3.11（本项目记录的本地运行环境为 Python 3.11.18）
- 依赖版本见 `requirements.txt`

## 安装与运行

在本目录打开 PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\src\build_dataset.py
.\.venv\Scripts\python.exe .\src\train_classifier.py
.\.venv\Scripts\python.exe .\src\train_regressor.py
.\.venv\Scripts\python.exe .\src\agent.py --demo
.\.venv\Scripts\python.exe .\src\evaluate_tasks.py
```

命令行交互：

```powershell
.\.venv\Scripts\python.exe .\src\agent.py
```

网页原型：

```powershell
.\.venv\Scripts\python.exe .\src\web_app.py
```

启动后在浏览器打开 `http://127.0.0.1:5000`。停止服务按 `Ctrl+C`。网页仅监听本机演示，不包含线上账号或真实交易服务。

## 示例输入

- 买方：`想买个降噪耳机，预算1500元以内`
- 卖方：`想出一台iPad，原价4399元，九成新，用了10个月`

买方返回候选商品、价格与匹配度；卖方返回估价范围和文案草稿。低置信度结果会提示人工确认；数据无匹配时不强行推荐。

## 目录说明

- `data/`：由脚本生成的模拟挂牌数据和需求样例；不是平台抓取数据，不含真实用户个人信息。
- `src/`：数据构造、训练、检索、Agent、网页和评估代码。
- `models/`：训练生成的模型文件。也可按安装步骤重训。
- `results/`、`figures/`：当前项目评估记录、演示实录和图表。
- `figures/web_ui_demo.png`：网页原型截图。

## 组件、数据与边界

主要第三方组件、版本、许可证及官方来源见随提交材料提供的《复用组件、来源与许可证说明》PDF。项目未调用通用大模型 API、未使用外部托管 Agent 服务，也未复用独立开源 Agent skill；核心 Agent 流程、规则、数据构造及评估脚本由本项目编写，机器学习算法由 scikit-learn 实现。

语料为脚本合成的教学样例，不能代表真实市场分布。商品详情中的卖家联系方式属于演示占位信息，不是真实可联系账号；不得据此联系或用于实际交易。估价仅作教学演示，不构成交易承诺。

本仓库没有附带项目专属开源许可证声明；第三方依赖仍按各自许可证使用。仓库中不应放置密钥、真实联系方式或未经许可的用户数据。


## 发布到 GitHub

公开仓库地址：<https://github.com/lumaggie814-dotcom/campus_secondhand_agent>

如果本机具备 GitHub 登录与仓库写权限，在 PowerShell 中运行 `./push_to_github.ps1`。脚本先检查远端 `main` 仅包含创建仓库时的初始 README，确认后才用 `--force-with-lease` 推送本地代码；若远端已有其他文件，脚本会停止，不覆盖远端内容。