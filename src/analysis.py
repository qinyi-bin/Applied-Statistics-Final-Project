# -*- coding: utf-8 -*-
"""
统计检验与风格轮动分析脚本

输入：data/processed/ 下由 build_factors.py 生成的周收益率序列
输出：
  results/tables/*.csv   全部统计检验结果表
  results/figures/*.png  图表
分析内容：
  1. 描述性统计（均值/标准差/偏度/峰度/JB 正态性检验）
  2. 因子溢价显著性：单样本 t 检验 + Newey-West 稳健 t + Wilcoxon 符号秩检验
  3. 五分位组合差异：单因素方差分析 ANOVA + Kruskal-Wallis + 单调性检验
  4. 回归分析：CAPM 回归（alpha、beta 及显著性，Newey-West 标准误）
  5. 相关性分析：因子多空收益 Pearson / Spearman 相关矩阵及显著性
  6. 风格轮动：年度胜率、滚动累计收益、季度最优因子转移矩阵、
     因子收益自相关（Ljung-Box）、卡方检验（最优因子是否随年份独立）
"""
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

FACTORS = ["value", "growth", "momentum", "size", "quality"]
CN = {"value": "价值", "growth": "成长", "momentum": "动量", "size": "小盘", "quality": "质量"}
RF_ANNUAL = 0.015  # 无风险利率近似（1 年期存款/国债利率量级），仅用于 CAPM 超额收益
RF_WEEK = RF_ANNUAL / 52


def load_data():
    weekly = {}
    for f in FACTORS:
        df = pd.read_csv(os.path.join(PROC, f"weekly_returns_{f}.csv"),
                         index_col=0, parse_dates=True)
        weekly[f] = df
    mkt = pd.read_csv(os.path.join(PROC, "weekly_market.csv"),
                      index_col=0, parse_dates=True)["market"]
    ls = pd.DataFrame({f: weekly[f]["LS"] for f in FACTORS}).dropna()
    return weekly, ls, mkt


# ------------------------------------------------------------- 1 描述性统计
def descriptive(ls: pd.DataFrame):
    rows = []
    for f in FACTORS:
        s = ls[f].dropna()
        jb_stat, jb_p = stats.jarque_bera(s)
        rows.append({
            "因子": CN[f],
            "观测周数": len(s),
            "周均收益率(%)": s.mean() * 100,
            "周收益率标准差(%)": s.std() * 100,
            "年化收益率(%)": ((1 + s.mean()) ** 52 - 1) * 100,
            "年化波动率(%)": s.std() * np.sqrt(52) * 100,
            "偏度": stats.skew(s),
            "峰度(超额)": stats.kurtosis(s),
            "最小值(%)": s.min() * 100,
            "最大值(%)": s.max() * 100,
            "JB统计量": jb_stat,
            "JB检验p值": jb_p,
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "1_descriptive_stats.csv"), index=False, float_format="%.4f")
    return out


# ------------------------------------------------------------- 2 t 检验
def nw_ttest(s: pd.Series, lags: int = 4):
    """Newey-West 稳健 t 检验（对常数回归）。"""
    x = np.ones(len(s))
    m = sm.OLS(s.values, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m.params[0], m.tvalues[0], m.pvalues[0]


def premium_tests(ls: pd.DataFrame):
    rows = []
    for f in FACTORS:
        s = ls[f].dropna()
        t_stat, t_p = stats.ttest_1samp(s, 0)
        _, nw_t, nw_p = nw_ttest(s)
        w_stat, w_p = stats.wilcoxon(s)
        rows.append({
            "因子": CN[f],
            "周均多空收益(%)": s.mean() * 100,
            "t统计量": t_stat,
            "t检验p值": t_p,
            "NW-t统计量": nw_t,
            "NW-t p值": nw_p,
            "Wilcoxon统计量": w_stat,
            "Wilcoxon p值": w_p,
            "5%水平显著": "是" if nw_p < 0.05 else "否",
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "2_premium_ttest.csv"), index=False, float_format="%.4f")
    return out


# ------------------------------------------------------------- 3 ANOVA
def anova_tests(weekly: dict):
    rows = []
    for f in FACTORS:
        df = weekly[f]
        groups = [df[f"Q{q}"].dropna() for q in range(1, 6)]
        f_stat, f_p = stats.f_oneway(*groups)
        kw_stat, kw_p = stats.kruskal(*groups)
        # 分位组合均值的单调性（Spearman 秩相关：组序号 vs 组均值）
        means = [g.mean() for g in groups]
        mono_r, mono_p = stats.spearmanr(range(1, 6), means)
        rows.append({
            "因子": CN[f],
            **{f"Q{q}周均(%)": means[q - 1] * 100 for q in range(1, 6)},
            "ANOVA F": f_stat, "ANOVA p": f_p,
            "Kruskal-Wallis H": kw_stat, "KW p": kw_p,
            "单调性Spearman": mono_r,
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "3_anova.csv"), index=False, float_format="%.4f")
    return out


# ------------------------------------------------------------- 4 CAPM 回归
def capm_regressions(ls: pd.DataFrame, mkt: pd.Series):
    rows = []
    for f in FACTORS:
        df = pd.concat([ls[f], mkt], axis=1, join="inner").dropna()
        y = df[f].values
        x = sm.add_constant(df["market"].values - RF_WEEK)
        m = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        rows.append({
            "因子": CN[f],
            "alpha(周,%)": m.params[0] * 100,
            "alpha年化(%)": ((1 + m.params[0]) ** 52 - 1) * 100,
            "alpha t值": m.tvalues[0],
            "alpha p值": m.pvalues[0],
            "beta": m.params[1],
            "beta t值": m.tvalues[1],
            "beta p值": m.pvalues[1],
            "R2": m.rsquared,
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "4_capm_regression.csv"), index=False, float_format="%.4f")
    return out


# ------------------------------------------------------------- 5 相关性
def correlation_analysis(ls: pd.DataFrame):
    pear = ls.corr(method="pearson")
    spear = ls.corr(method="spearman")
    n = len(ls)
    pvals = pd.DataFrame(index=FACTORS, columns=FACTORS, dtype=float)
    for a in FACTORS:
        for b in FACTORS:
            if a == b:
                pvals.loc[a, b] = 0.0
            else:
                _, p = stats.pearsonr(ls[a], ls[b])
                pvals.loc[a, b] = p
    pear.rename(index=CN, columns=CN).to_csv(
        os.path.join(TAB, "5_corr_pearson.csv"), float_format="%.4f")
    spear.rename(index=CN, columns=CN).to_csv(
        os.path.join(TAB, "5_corr_spearman.csv"), float_format="%.4f")
    pvals.rename(index=CN, columns=CN).to_csv(
        os.path.join(TAB, "5_corr_pvalues.csv"), float_format="%.4f")
    return pear, spear, pvals


# ------------------------------------------------------------- 6 风格轮动
def rotation_analysis(ls: pd.DataFrame):
    # 6.1 年度表现与胜率
    yearly = ls.groupby(ls.index.year).apply(lambda d: (1 + d).prod() - 1) * 100
    yearly.rename(columns=CN).to_csv(os.path.join(TAB, "6_yearly_returns.csv"),
                                     float_format="%.2f")
    winrate = ls.groupby(ls.index.year).apply(lambda d: (d > 0).mean()) * 100
    winrate.rename(columns=CN).to_csv(os.path.join(TAB, "6_yearly_winrate.csv"),
                                      float_format="%.1f")

    # 6.2 季度最优因子及转移矩阵（剔除不足 6 周的不完整季度）
    q_grp = ls.groupby(pd.PeriodIndex(ls.index, freq="Q"))
    q_ret = q_grp.apply(lambda d: (1 + d).prod() - 1)
    q_ret = q_ret[q_grp.size() >= 6]
    best = q_ret.idxmax(axis=1)
    trans = pd.crosstab(best.shift(1), best, dropna=False)
    trans = trans.reindex(index=FACTORS, columns=FACTORS, fill_value=0)
    trans.rename(index=CN, columns=CN).to_csv(os.path.join(TAB, "6_transition_matrix.csv"))
    persist = np.trace(trans.values) / trans.values.sum() if trans.values.sum() else np.nan

    # 6.3 因子收益自相关（是否存在可利用的持续性）：Ljung-Box
    rows = []
    for f in FACTORS:
        lb = sm.stats.acorr_ljungbox(ls[f], lags=[4, 12], return_df=True)
        ac1 = ls[f].autocorr(1)
        rows.append({
            "因子": CN[f], "一阶自相关": ac1,
            "LB(4)统计量": lb["lb_stat"].iloc[0], "LB(4) p值": lb["lb_pvalue"].iloc[0],
            "LB(12)统计量": lb["lb_stat"].iloc[1], "LB(12) p值": lb["lb_pvalue"].iloc[1],
        })
    lb_out = pd.DataFrame(rows)
    lb_out.to_csv(os.path.join(TAB, "6_autocorrelation.csv"), index=False, float_format="%.4f")

    # 6.4 卡方检验：每季最优因子分布是否偏离均匀（有无“常胜”风格）
    cnt = best.value_counts().reindex(FACTORS, fill_value=0)
    chi2, chi_p = stats.chisquare(cnt.values)
    with open(os.path.join(TAB, "6_rotation_chi2.txt"), "w") as fh:
        fh.write(f"季度最优因子次数: {dict(zip([CN[f] for f in cnt.index], cnt.values))}\n")
        fh.write(f"最优因子延续概率(转移矩阵对角线占比): {persist:.3f}\n")
        fh.write(f"均匀分布卡方检验: chi2={chi2:.3f}, p={chi_p:.4f}\n")
    return yearly, q_ret, best, trans, persist, lb_out, (chi2, chi_p)


# ------------------------------------------------------------- 绘图
def make_figures(weekly, ls, mkt, yearly, q_ret, pear):
    # 图1: 多空组合累计净值
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for f in FACTORS:
        (1 + ls[f]).cumprod().plot(ax=ax, label=CN[f], lw=1.6)
    (1 + mkt.reindex(ls.index).fillna(0)).cumprod().plot(
        ax=ax, label="沪深300", color="grey", ls="--", lw=1.2)
    ax.axhline(1, color="k", lw=0.5)
    ax.set_title("五大风格因子多空组合累计净值（Q5-Q1，每月末调仓）")
    ax.set_ylabel("累计净值")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_cumulative_ls.png"), dpi=150)

    # 图2: 五分位组合年化收益柱状图
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True)
    for ax, f in zip(axes, FACTORS):
        ann = [((1 + weekly[f][f"Q{q}"].mean()) ** 52 - 1) * 100 for q in range(1, 6)]
        ax.bar([f"Q{q}" for q in range(1, 6)], ann,
               color=["#c0504d" if a < 0 else "#4f81bd" for a in ann])
        ax.set_title(CN[f])
        ax.axhline(0, color="k", lw=0.5)
    axes[0].set_ylabel("年化收益率(%)")
    fig.suptitle("各因子五分位组合年化收益率（Q1 因子值最低 → Q5 最高）", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_quintile_returns.png"), dpi=150, bbox_inches="tight")

    # 图3: 周收益分布直方图
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), sharey=True)
    for ax, f in zip(axes, FACTORS):
        s = ls[f] * 100
        ax.hist(s, bins=30, color="#4f81bd", alpha=0.8, density=True)
        xs = np.linspace(s.min(), s.max(), 200)
        ax.plot(xs, stats.norm.pdf(xs, s.mean(), s.std()), "r-", lw=1.2)
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.set_title(f"{CN[f]} (偏度{stats.skew(s):.2f})")
    axes[0].set_ylabel("密度")
    fig.suptitle("多空组合周收益率分布 vs 正态分布", y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_return_dist.png"), dpi=150, bbox_inches="tight")

    # 图4: 相关系数热力图
    fig, ax = plt.subplots(figsize=(6, 5))
    mat = pear.values
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(5), [CN[f] for f in FACTORS])
    ax.set_yticks(range(5), [CN[f] for f in FACTORS])
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(mat[i, j]) > 0.5 else "black")
    ax.set_title("因子多空周收益 Pearson 相关系数")
    fig.colorbar(im, shrink=0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_correlation.png"), dpi=150)

    # 图5: 年度收益热力图（风格轮动）
    fig, ax = plt.subplots(figsize=(9, 4.2))
    mat = yearly[FACTORS].values.astype(float)
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto",
                   vmin=-np.abs(mat).max(), vmax=np.abs(mat).max())
    ax.set_xticks(range(5), [CN[f] for f in FACTORS])
    ax.set_yticks(range(len(yearly)), yearly.index.astype(str))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=9)
    ax.set_title("因子多空组合年度收益率(%) —— 风格轮动全景")
    fig.colorbar(im, shrink=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_yearly_heatmap.png"), dpi=150)

    # 图6: 26 周滚动累计收益（轮动动态）
    fig, ax = plt.subplots(figsize=(10, 5))
    roll = (1 + ls).rolling(26).apply(np.prod, raw=True) - 1
    for f in FACTORS:
        (roll[f] * 100).plot(ax=ax, label=CN[f], lw=1.4)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title("因子多空组合 26 周滚动累计收益率(%)")
    ax.set_ylabel("滚动半年收益(%)")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_rolling_26w.png"), dpi=150)

    # 图7: 季度最优因子条带图
    fig, ax = plt.subplots(figsize=(10, 2.8))
    best = q_ret.idxmax(axis=1)
    colors = dict(zip(FACTORS, plt.cm.tab10.colors[:5]))
    for i, (q, f) in enumerate(best.items()):
        ax.barh(0, 1, left=i, color=colors[f], edgecolor="white")
        ax.text(i + 0.5, 0, CN[f][0], ha="center", va="center", color="white", fontsize=9)
    ax.set_xticks(np.arange(len(best)) + 0.5)
    ax.set_xticklabels([str(q) for q in best.index], rotation=60, fontsize=8)
    ax.set_yticks([])
    ax.set_title("每季度表现最优的风格因子")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[f]) for f in FACTORS]
    ax.legend(handles, [CN[f] for f in FACTORS], ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.45))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_quarterly_best.png"), dpi=150, bbox_inches="tight")
    plt.close("all")


def main():
    weekly, ls, mkt = load_data()
    print(f"多空收益样本: {ls.shape[0]} 周, {ls.index[0].date()} ~ {ls.index[-1].date()}")

    desc = descriptive(ls)
    print("\n=== 描述性统计 ===")
    print(desc.to_string(index=False))

    tt = premium_tests(ls)
    print("\n=== 因子溢价 t 检验 ===")
    print(tt.to_string(index=False))

    an = anova_tests(weekly)
    print("\n=== ANOVA ===")
    print(an.to_string(index=False))

    capm = capm_regressions(ls, mkt)
    print("\n=== CAPM 回归 ===")
    print(capm.to_string(index=False))

    pear, spear, pvals = correlation_analysis(ls)
    print("\n=== Pearson 相关矩阵 ===")
    print(pear.round(3).to_string())

    yearly, q_ret, best, trans, persist, lb_out, chi = rotation_analysis(ls)
    print("\n=== 年度收益(%) ===")
    print(yearly.round(2).to_string())
    print(f"\n季度最优因子延续概率: {persist:.3f}")
    print(f"卡方检验(最优因子均匀性): chi2={chi[0]:.3f}, p={chi[1]:.4f}")
    print("\n=== 因子收益自相关 ===")
    print(lb_out.to_string(index=False))

    make_figures(weekly, ls, mkt, yearly, q_ret, pear)
    print("\n图表与结果已输出至 results/")


if __name__ == "__main__":
    main()
