# -*- coding: utf-8 -*-
"""
数据下载脚本：沪深 300 成分股 日行情 + 日频估值 + 季频财务指标
数据来源：AKShare（东方财富 / 中证指数 / 新浪财经免费接口）

下载内容：
1. 沪深 300 最新成分股名单        -> data/raw/constituents.csv
2. 上交所/深交所股票基本信息(上市日期) -> data/raw/listing_info.csv
3. 每只成分股 2020-07-01 至 2026-06-30 后复权日行情 -> data/raw/price/{code}.csv
4. 每只成分股 日频估值指标（PB、PE(TTM)、总市值等）  -> data/raw/valuation/{code}.csv
5. 每只成分股 季频财务分析指标（ROE、营收/净利同比等，含公告日期） -> data/raw/financial/{code}.csv
6. 沪深 300 指数日行情 -> data/raw/index_csi300.csv

用法： python src/data_download.py
"""
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import akshare as ak
import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
START_DATE = "20200701"  # 提前 1 年，供动量因子回看窗口使用
END_DATE = "20260630"

os.makedirs(BASE, exist_ok=True)
for sub in ("price", "valuation", "financial"):
    os.makedirs(os.path.join(BASE, sub), exist_ok=True)


def retry(func, n=4, wait=2.0, **kwargs):
    """简单重试封装：免费接口偶发断连，指数退避重试。"""
    for i in range(n):
        try:
            return func(**kwargs)
        except Exception:
            if i == n - 1:
                raise
            time.sleep(wait * (2 ** i))


def download_constituents() -> pd.DataFrame:
    path = os.path.join(BASE, "constituents.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"成分券代码": str})
    df = retry(ak.index_stock_cons_csindex, symbol="000300")
    df.to_csv(path, index=False)
    return pd.read_csv(path, dtype={"成分券代码": str})


def download_listing_info() -> pd.DataFrame:
    path = os.path.join(BASE, "listing_info.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"code": str})
    sh = retry(ak.stock_info_sh_name_code, symbol="主板A股")
    sh = sh.rename(columns={"证券代码": "code", "证券简称": "name", "上市日期": "list_date"})[
        ["code", "name", "list_date"]
    ]
    try:
        sh_star = retry(ak.stock_info_sh_name_code, symbol="科创板")
        sh_star = sh_star.rename(
            columns={"证券代码": "code", "证券简称": "name", "上市日期": "list_date"}
        )[["code", "name", "list_date"]]
    except Exception:
        sh_star = pd.DataFrame(columns=["code", "name", "list_date"])
    sz = retry(ak.stock_info_sz_name_code, symbol="A股列表")
    sz = sz.rename(columns={"A股代码": "code", "A股简称": "name", "A股上市日期": "list_date"})[
        ["code", "name", "list_date"]
    ]
    df = pd.concat([sh, sh_star, sz], ignore_index=True)
    df["code"] = df["code"].astype(str).str.zfill(6)
    df.to_csv(path, index=False)
    return df


def download_stock(code: str):
    # 1) 后复权日行情
    p = os.path.join(BASE, "price", f"{code}.csv")
    if not os.path.exists(p):
        df = retry(
            ak.stock_zh_a_hist,
            symbol=code,
            period="daily",
            start_date=START_DATE,
            end_date=END_DATE,
            adjust="hfq",
        )
        df.to_csv(p, index=False)
        time.sleep(0.3)

    # 2) 日频估值（东财“价值分析”：PB、PE(TTM)、总市值，2018 年至今）
    p = os.path.join(BASE, "valuation", f"{code}.csv")
    if not os.path.exists(p):
        df = retry(ak.stock_value_em, symbol=code)
        df.to_csv(p, index=False)
        time.sleep(0.3)

    # 3) 季频财务分析指标（含公告日期 NOTICE_DATE，用于避免前视偏差）
    p = os.path.join(BASE, "financial", f"{code}.csv")
    if not os.path.exists(p):
        suffix = "SH" if code.startswith(("6", "9")) else ("BJ" if code.startswith(("4", "8")) else "SZ")
        df = retry(
            ak.stock_financial_analysis_indicator_em,
            symbol=f"{code}.{suffix}",
            indicator="按报告期",
        )
        keep = [
            "SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE",
            "ROEJQ",               # 加权净资产收益率(%)
            "TOTALOPERATEREVETZ",  # 营业总收入同比增长(%)
            "PARENTNETPROFITTZ",   # 归母净利润同比增长(%)
            "ZCFZL",               # 资产负债率(%)
            "XSMLL",               # 毛利率(%)
            "ZZCJLL",              # 总资产净利率(%)
        ]
        df = df[[c for c in keep if c in df.columns]]
        df.to_csv(p, index=False)
        time.sleep(0.3)


def download_index():
    path = os.path.join(BASE, "index_csi300.csv")
    if os.path.exists(path):
        return
    df = retry(ak.stock_zh_index_daily, symbol="sh000300")
    df.to_csv(path, index=False)


def main():
    cons = download_constituents()
    codes = sorted(cons["成分券代码"].astype(str).str.zfill(6).unique())
    print(f"沪深300成分股数量: {len(codes)}")

    try:
        download_listing_info()
    except Exception:
        # 交易所官网接口可能被网络策略阻断；此时在特征工程阶段用
        # “行情首个交易日”近似上市日期（对样本期内新上市股票足够准确）。
        print("上市日期列表下载失败，后续用行情首日近似上市日期", flush=True)

    download_index()

    # 多轮下载：每轮并发拉取，失败的股票进入下一轮重试
    todo = list(codes)
    for round_no in range(1, 6):
        if not todo:
            break
        failed = []
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(download_stock, c): c for c in todo}
            for fut in as_completed(futs):
                c = futs[fut]
                try:
                    fut.result()
                    done_cnt += 1
                    if done_cnt % 20 == 0:
                        print(f"第{round_no}轮 [{done_cnt}/{len(todo)}]", flush=True)
                except Exception as e:
                    failed.append(c)
                    print(f"下载失败 {c}: {type(e).__name__}: {e}", flush=True)
        print(f"第{round_no}轮结束，失败 {len(failed)} 只", flush=True)
        todo = failed
        time.sleep(5)

    print(f"全部完成，最终失败 {len(todo)} 只: {todo}")


if __name__ == "__main__":
    main()
