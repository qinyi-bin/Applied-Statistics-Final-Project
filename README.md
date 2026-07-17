# Applied-Statistics-Final-Project

A 股市场风格因子的统计检验与风格轮动分析——基于沪深 300 成分股 2021–2026 年周度数据。

## 项目结构

```
├── report.md                  # 完整研究报告（含全部结论与图表）
├── requirements.txt           # Python 依赖
├── src/
│   ├── data_download.py       # 数据下载（AKShare 免费接口，含并发重试）
│   ├── build_factors.py       # 数据清洗 + 五因子构建 + 五分位组合周收益
│   └── analysis.py            # 统计检验（t/ANOVA/回归/相关/轮动）+ 绘图
├── data/
│   ├── raw/                   # 原始数据（行情/估值/财务，已 gitignore，可复现下载）
│   └── processed/             # 因子面板与组合周收益（已入库）
└── results/
    ├── tables/                # 全部检验结果表（CSV）
    └── figures/               # 全部图表（PNG）
```

## 复现步骤

```bash
pip install -r requirements.txt
python src/data_download.py   # 约 20–30 分钟（免费接口限速）
python src/build_factors.py
python src/analysis.py
```

## 核心结论（详见 report.md）

- 小盘因子是样本期内唯一稳健显著的正溢价因子（周均 0.53%，NW-t = 3.14，p = 0.0017），CAPM 调整后年化 α 约 32.7%；
- 质量因子呈负溢价（高 ROE 反而跑输），与其和小盘因子 −0.52 的显著负相关有关；
- 价值、成长、动量全样本溢价不显著，但年度收益剧烈轮动（±30%–56%）；
- 风格轮动非随机：季度最优因子分布显著偏离均匀（χ² 检验 p = 0.027），冠军风格延续概率 42%（随机基准 20%），小盘因子收益存在显著正自相关（Ljung-Box p < 0.001）。
