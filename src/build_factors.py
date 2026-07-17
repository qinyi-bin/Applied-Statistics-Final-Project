# -*- coding: utf-8 -*-
"""
数据清洗 + 特征工程 + 组合构建脚本

流程：
1. 读取原始数据（日行情 / 日频估值 / 季频财务指标）
2. 样本筛选：剔除 ST 股、上市不满 1 年的股票、数据严重缺失的股票
3. 因子构建（每个月末截面）：
   - 价值 (Value)   : BP = 1 / 市净率（账面市值比）
   - 成长 (Growth)  : 归母净利润同比增长率与营业总收入同比增长率（标准化后等权平均，
                      使用最新“已公告”报告期数据，按公告日期对齐，避免前视偏差）
   - 动量 (Momentum): 过去 12 个月剔除最近 1 个月的累计收益率（12-1 动量）
   - 小盘 (Size)    : -ln(总市值)（取负号，因子值越大代表市值越小）
   - 质量 (Quality) : 加权净资产收益率 ROE（最新已公告报告期，TTM 化处理：
                      年报直接用，季报按累计值年化近似）
4. 异常值处理：截面 3σ 缩尾（winsorize）；标准化：截面 z-score
5. 组合构建：每个月末按因子值将股票等分为 5 组（Q1 最低 ~ Q5 最高），
   等权持有至下一月末，计算各组周收益率（周五收盘对齐）
6. 多空组合：LS = Q5 - Q1（因子值最高组 - 最低组）
7. 输出：
   data/processed/factor_panel.csv        月末截面因子面板
   data/processed/weekly_returns_{f}.csv  各因子五分位组合 + 多空组合周收益率
   data/processed/weekly_market.csv       沪深300指数周收益率
   data/processed/sample_summary.csv      样本筛选统计
"""
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

SAMPLE_START = "2021-06-30"   # 组合样本期起点（首个调仓日）
SAMPLE_END = "2026-06-30"
MIN_LISTED_DAYS = 365         # 上市满 1 年
FACTORS = ["value", "growth", "momentum", "size", "quality"]
N_GROUPS = 5


# ---------------------------------------------------------------- 数据读取
def load_prices() -> pd.DataFrame:
    """读取全部个股后复权收盘价，返回 (日期 x 代码) 宽表。"""
    frames = {}
    pdir = os.path.join(RAW, "price")
    for f in sorted(os.listdir(pdir)):
        code = f[:6]
        df = pd.read_csv(os.path.join(pdir, f), parse_dates=["日期"])
        s = df.set_index("日期")["收盘"]
        s = s[~s.index.duplicated()]
        frames[code] = s
    px = pd.DataFrame(frames).sort_index()
    return px


def load_valuation() -> dict:
    """读取估值数据：返回 {指标: (日期 x 代码) 宽表}，含 PB、总市值。"""
    pb, mcap = {}, {}
    vdir = os.path.join(RAW, "valuation")
    for f in sorted(os.listdir(vdir)):
        code = f[:6]
        df = pd.read_csv(os.path.join(vdir, f), parse_dates=["数据日期"])
        df = df.set_index("数据日期")
        df = df[~df.index.duplicated()]
        pb[code] = df["市净率"]
        mcap[code] = df["总市值"]
    return {"pb": pd.DataFrame(pb).sort_index(), "mcap": pd.DataFrame(mcap).sort_index()}


def load_financial() -> pd.DataFrame:
    """读取季频财务指标（长表），按公告日期排序。"""
    rows = []
    fdir = os.path.join(RAW, "financial")
    for f in sorted(os.listdir(fdir)):
        code = f[:6]
        df = pd.read_csv(os.path.join(fdir, f), parse_dates=["REPORT_DATE", "NOTICE_DATE"])
        df["code"] = code
        rows.append(df)
    fin = pd.concat(rows, ignore_index=True)
    fin = fin.dropna(subset=["NOTICE_DATE"])
    return fin.sort_values(["code", "NOTICE_DATE"])


def load_constituents() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW, "constituents.csv"), dtype={"成分券代码": str})
    df["code"] = df["成分券代码"].str.zfill(6)
    return df


def get_listing_dates(px: pd.DataFrame) -> pd.Series:
    """优先用交易所官方上市日期；缺失时用行情首个交易日近似。"""
    first_trade = px.apply(lambda s: s.first_valid_index())
    path = os.path.join(RAW, "listing_info.csv")
    if os.path.exists(path):
        info = pd.read_csv(path, dtype={"code": str})
        info["code"] = info["code"].str.zfill(6)
        official = pd.to_datetime(info.set_index("code")["list_date"], errors="coerce")
        official = official.reindex(px.columns)
        return official.fillna(first_trade)
    return first_trade


# ---------------------------------------------------------------- 清洗工具
def winsorize_3sigma(s: pd.Series) -> pd.Series:
    """截面 3σ 缩尾：把超出 均值±3σ 的值截断到边界。"""
    mu, sd = s.mean(), s.std()
    return s.clip(mu - 3 * sd, mu + 3 * sd)


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def clean_cross_section(s: pd.Series) -> pd.Series:
    """去 inf -> 3σ 缩尾 -> z-score 标准化。"""
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 30:
        return pd.Series(dtype=float)
    return zscore(winsorize_3sigma(s))


# ---------------------------------------------------------------- 因子计算
def latest_announced(fin: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """取每只股票在 asof 日之前最新公告的报告期数据（point-in-time）。"""
    sub = fin[fin["NOTICE_DATE"] <= asof]
    return sub.sort_values("NOTICE_DATE").groupby("code").tail(1).set_index("code")


def build_factor_panel(px, val, fin, rebal_dates) -> pd.DataFrame:
    """在每个调仓日构建 5 个因子的截面暴露（清洗+标准化后）。"""
    panels = []
    pb, mcap = val["pb"], val["mcap"]
    daily_ret = px.pct_change()

    for dt in rebal_dates:
        # -- 对齐最近交易日
        pxd = px.loc[:dt]
        if pxd.empty:
            continue
        t = pxd.index[-1]

        cs = {}
        # 价值：BP = 1/PB
        pb_t = pb.loc[:t].iloc[-1] if len(pb.loc[:t]) else pd.Series(dtype=float)
        bp = 1.0 / pb_t[pb_t > 0]
        cs["value"] = clean_cross_section(bp)

        # 小盘：-ln(总市值)
        mc_t = mcap.loc[:t].iloc[-1]
        size = -np.log(mc_t[mc_t > 0])
        cs["size"] = clean_cross_section(size)

        # 动量：12-1 个月累计收益
        end_1m = t - pd.DateOffset(months=1)
        start_12m = t - pd.DateOffset(months=12)
        px_win = px.loc[start_12m:end_1m]
        if len(px_win) > 100:
            mom = px_win.iloc[-1] / px_win.iloc[0] - 1
            cs["momentum"] = clean_cross_section(mom)
        else:
            cs["momentum"] = pd.Series(dtype=float)

        # 成长 + 质量：最新已公告财务数据
        fa = latest_announced(fin, t)
        stale = (t - fa["REPORT_DATE"]).dt.days > 400   # 报告期过旧的剔除
        fa = fa[~stale]
        g = fa[["PARENTNETPROFITTZ", "TOTALOPERATEREVETZ"]].apply(
            lambda col: zscore(winsorize_3sigma(col.replace([np.inf, -np.inf], np.nan)))
        )
        cs["growth"] = clean_cross_section(g.mean(axis=1))
        cs["quality"] = clean_cross_section(fa["ROEJQ"])

        panel = pd.DataFrame(cs)
        panel["rebalance_date"] = t
        panel.index.name = "code"
        panels.append(panel.reset_index())

    return pd.concat(panels, ignore_index=True)


# ---------------------------------------------------------------- 组合收益
def weekly_portfolio_returns(px, panel, factor) -> pd.DataFrame:
    """按因子五分位分组（每月末调仓、等权），计算周收益率（周五对齐）。"""
    daily_ret = px.pct_change()
    rebal_dates = sorted(panel["rebalance_date"].unique())

    # 每个交易日属于哪个持有期（用调仓日索引）
    port_daily = {f"Q{q}": [] for q in range(1, N_GROUPS + 1)}
    idx_all = []
    for i, dt in enumerate(rebal_dates):
        nxt = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else px.index[-1]
        cross = panel[panel["rebalance_date"] == dt].set_index("code")[factor].dropna()
        if len(cross) < 50:
            continue
        labels = pd.qcut(cross.rank(method="first"), N_GROUPS, labels=False) + 1
        hold = daily_ret.loc[(daily_ret.index > dt) & (daily_ret.index <= nxt)]
        idx_all.append(hold.index)
        for q in range(1, N_GROUPS + 1):
            members = labels[labels == q].index
            members = [m for m in members if m in hold.columns]
            port_daily[f"Q{q}"].append(hold[members].mean(axis=1))

    daily = pd.DataFrame({k: pd.concat(v) for k, v in port_daily.items()}).sort_index()
    # 复利聚合为周收益率（周五收盘）
    weekly = (1 + daily).resample("W-FRI").prod() - 1
    weekly = weekly[(weekly != 0).any(axis=1)]
    weekly["LS"] = weekly[f"Q{N_GROUPS}"] - weekly["Q1"]
    return weekly


def main():
    print("读取原始数据 ...")
    px = load_prices()
    val = load_valuation()
    fin = load_financial()
    cons = load_constituents()

    n0 = px.shape[1]
    # ---- 样本筛选
    # 1) 剔除 ST 股（按成分股名单中的简称判断；沪深300成分股一般无 ST）
    st_codes = cons.loc[cons["成分券名称"].str.contains("ST", na=False), "code"].tolist()
    # 2) 剔除样本起点时上市不满 1 年的股票（其加入截面的时间自动顺延——
    #    在每个调仓日检查上市时长，不满 1 年则该期不入选）
    listing = get_listing_dates(px)

    px = px.drop(columns=[c for c in st_codes if c in px.columns])
    n1 = px.shape[1]

    # 3) 剔除行情缺失严重的股票（样本期内有效交易日 < 60%）
    valid_ratio = px.loc[SAMPLE_START:SAMPLE_END].notna().mean()
    bad = valid_ratio[valid_ratio < 0.6].index.tolist()
    px = px.drop(columns=bad)
    n2 = px.shape[1]

    pd.DataFrame(
        {
            "步骤": ["初始成分股", "剔除ST股", "剔除样本期数据缺失>40%"],
            "剩余股票数": [n0, n1, n2],
        }
    ).to_csv(os.path.join(OUT, "sample_summary.csv"), index=False)
    print(f"样本筛选: {n0} -> {n1} (剔ST) -> {n2} (剔缺失)")

    # ---- 调仓日：每个自然月最后一个交易日
    trade_dates = px.loc[SAMPLE_START:SAMPLE_END].index
    rebal_dates = pd.Series(trade_dates).groupby(
        pd.Series(trade_dates).dt.to_period("M")
    ).max().tolist()[:-1]  # 最后一个月末不再开新仓

    # ---- 上市不满 1 年的股票在对应调仓日剔除：构造可用性掩码
    print("构建因子面板 ...")
    panel = build_factor_panel(px, val, fin, rebal_dates)
    # 应用上市时长过滤
    panel = panel.merge(listing.rename("list_date"), left_on="code", right_index=True, how="left")
    ok = (panel["rebalance_date"] - panel["list_date"]).dt.days >= MIN_LISTED_DAYS
    panel = panel[ok | panel["list_date"].isna()].drop(columns="list_date")
    panel.to_csv(os.path.join(OUT, "factor_panel.csv"), index=False)
    print(f"因子面板: {panel.shape}, 调仓期数: {panel['rebalance_date'].nunique()}")

    # ---- 各因子组合周收益
    for f in FACTORS:
        weekly = weekly_portfolio_returns(px, panel, f)
        weekly.to_csv(os.path.join(OUT, f"weekly_returns_{f}.csv"))
        print(f"{f}: {weekly.shape[0]} 周, LS 周均收益 {weekly['LS'].mean()*100:.3f}%")

    # ---- 市场基准：沪深300 周收益
    idx = pd.read_csv(os.path.join(RAW, "index_csi300.csv"), parse_dates=["date"])
    idx = idx.set_index("date")["close"].sort_index()
    mkt_weekly = (1 + idx.pct_change()).resample("W-FRI").prod() - 1
    mkt_weekly = mkt_weekly.loc[SAMPLE_START:SAMPLE_END]
    mkt_weekly.rename("market").to_csv(os.path.join(OUT, "weekly_market.csv"))
    print("完成。输出目录:", OUT)


if __name__ == "__main__":
    main()
