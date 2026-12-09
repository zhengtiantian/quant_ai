"""Three-layer upcoming catalyst collector and per-stock impact mapper.

Covers both My Holdings and Watchlist across three complementary layers:
  - Layer 1 (`L1_calendar`): Deterministic structured schedules — Nasdaq & Finnhub earnings
    (including ADR underlying listings 000660.KS, 2330.TW, ASML.AS) + options ATM-straddle
    implied moves, Nasdaq cash dividends & stock splits, Nasdaq economic calendar, official
    FOMC / BLS CPI & Nonfarm Payrolls / US policy dates, 13F deadlines, OpEx, and TSMC's
    monthly revenue release on the 10th.
  - Layer 2 (`L2_extracted`): Automated forward-event extraction from three free feeds per
    symbol — Google News forward-catalyst RSS, SEC EDGAR recent 8-K / 6-K filings, and the
    platform's MongoDB `news_articles` corpus — structured into dated events by the local LLM
    (LM Studio) with verified source URLs and stored in SQLite (`collected_catalysts`).
  - Layer 3 (`L3_web`): Daily / on-demand Claude CLI `WebSearch` sweep discovering upcoming
    conferences (e.g. Ignite, SC, AWS re:Invent, CES, GTC), product launches, regulatory /
    tariff / antitrust deadlines, and Wall Street catalyst previews into `collected_catalysts`.

Every stock in Holdings and Watchlist receives its own aggregated view (`per_stock`) combining:
  1. Direct company events (L1 + L2 + L3)
  2. Supply-chain & peer spillover events (e.g. NVDA/AVGO/MU earnings -> TSM/SKHY/INTC/STX)
  3. High-impact macro & policy events.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from datetime import time as dtime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

from . import events, news_store
from . import portfolio as pf
from .config import DATA_DIR, DB_PATH, connect_db

NEW_YORK = ZoneInfo("America/New_York")
DUBLIN = ZoneInfo("Europe/Dublin")

IMPLIED_TTL = 2 * 3600
RSS_TTL = 2 * 3600
SEC_TICKERS_TTL = 7 * 86400
SEC_FILINGS_TTL = 4 * 3600
L2_INTERVAL = 6 * 3600          # refresh Layer 2 extraction every 6 hours
L3_INTERVAL = 20 * 3600         # refresh Layer 3 web sweep once per weekday (~20h cooldown)
L3_AT_DUBLIN = dtime(12, 30)
L2_STALE_DAYS = 14              # drop unrefreshed L2 rows older than 14 days when a newer run completes
L3_STALE_DAYS = 14              # drop unrefreshed L3 rows older than 14 days when a newer sweep completes
FEED_CACHE_TTL = 45.0           # short in-process TTL so per-symbol callers don't recompute L1+dedupe N times

PURE_ETFS = {"SPY", "QQQ", "VOO", "IVV", "IWM", "DIA", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV"}

SEC_ROUTINE_ONLY_ITEMS = {"2.02", "5.03", "5.07", "7.01", "8.01", "9.01"}
SEC_CRITICAL_ITEMS = {"1.01", "1.02", "1.03", "1.05", "2.01", "2.05", "2.06", "4.02", "5.01"}

LOW_QUALITY_DOMAINS = {
    "5wpr.com",
    "opencurious.com",
    "fool.com",
    "insidermonkey.com",
    "investorplace.com",
    "247wallst.com",
}

CLICKBAIT_TITLE_RE = re.compile(
    r"\b(?:"
    r"should you buy|stocks? to buy|could be a huge day|what to watch|key metric to watch|"
    r"better buy|top \d+ .* stocks?|millionaire[- ]maker|is [a-z0-9.\-]+ a buy|"
    r"why .* stock (?:fell|rose|jumped|dropped|plunged|soared|is up|is down)|"
    r"here'?s why|price prediction|wall street analysts think|"
    r"report will tell|before (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r")\b",
    re.I,
)

EARNINGS_NOISE_RE = re.compile(
    r"\b(?:"
    r"earnings|q[1-4]\s+(?:results?|earnings|report)|financial results|quarterly results|"
    r"reports?\s+(?:on|in|next|this)|when .* reports?|before .* reports?|"
    r"ahead of .* (?:earnings|report|results)|report will tell|what to watch when .* reports?"
    r")\b|财报|季报|业绩|股价.*反转",
    re.I,
)

SEC_HEADERS = {
    "User-Agent": "QuantTradePortfolio/1.0 (personal-research@quant.local)",
    "Accept": "application/json",
}
RSS_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
}

# Every Form 8-K item, so the extraction model reads what an item is instead of guessing from its
# number (2026-11-02: an Item 2.03 debt issue had been described as a merger agreement).
SEC_ITEM_LABELS = {
    "1.01": "Material Definitive Agreement (重大协议)",
    "1.02": "Termination of Material Agreement (终止重大协议)",
    "1.03": "Bankruptcy or Receivership (破产/接管)",
    "1.05": "Material Cybersecurity Incident (重大网络安全事件)",
    "2.01": "Acquisition or Disposition of Assets (资产并购/处置)",
    "2.02": "Results of Operations & Financial Condition (经营业绩)",
    "2.03": "Direct Financial Obligation: debt issued or borrowed (发债/新增借款)",
    "2.04": "Financial Obligation Accelerated (债务加速到期)",
    "2.05": "Restructuring / Cost Exit Activities (重组/裁员计划)",
    "2.06": "Material Impairment (重大资产减值)",
    "3.01": "Listing / Delisting Notice (上市/退市通知)",
    "3.02": "Unregistered Sale of Equity (非公开发行股份)",
    "3.03": "Change to Security Holders' Rights (证券持有人权利变更)",
    "4.01": "Change of Auditor (更换审计师)",
    "4.02": "Prior Financial Statements Not Reliable (财报重述)",
    "5.01": "Change in Control (控制权变更)",
    "5.02": "Executive / Board Change (高管或董事变动)",
    "5.03": "Bylaws or Charter Amendment (章程修订)",
    "5.07": "Shareholder Vote Results (股东投票结果)",
    "7.01": "Regulation FD Disclosure / Investor Update (投资者披露/指引)",
    "8.01": "Other Material Events (重大事项公告)",
}
# Securities class-action solicitations ("Lead Plaintiff Deadline", "Investors who lost money"):
# a law firm's advert, not an event that moves the stock.
LAW_FIRM_AD_RE = re.compile(
    r"lead plaintiff|class action|securities fraud|investors? who (?:lost|purchased)|shareholder alert|investor alert|"
    r"reminds (?:investors|shareholders)|encourages .*(?:investors|shareholders)|deadline alert|"
    r"rosen law|pomerantz|levi & korsinsky|bragar eagel|glancy prongay|faruqi|bronstein|kessler topaz|"
    r"robbins geller|sueWallSt|claimsfiler|schall law|portnoy law|gainey mckenna|howard g\. smith|kirby mcinerney",
    re.I,
)

# Authoritative US macro, central bank & market-structure schedule (covers full 30-120d horizon).
OFFICIAL_MACRO_SCHEDULE: List[Dict[str, Any]] = [
    {"date": "2026-11-03", "country": "United States", "gmt": "All day",
     "event": "US Midterm Elections",
     "note_zh": "美国中期选举：国会席位决定关税政策、CHIPS半导体补贴、企业税与科技反垄断走向",
     "note_en": "US Midterm Elections: Congressional control shapes tariffs, CHIPS Act, tax & tech regulation"},
    {"date": "2026-11-06", "country": "United States", "gmt": "13:30",
     "event": "US Nonfarm Payrolls & Unemployment Rate (Oct)",
     "note_zh": "美国10月非农就业报告（08:30 ET），决定美联储12月降息路径与美债收益率",
     "note_en": "BLS Oct Employment Situation (08:30 ET), key input for Dec FOMC rate path & yields"},
    {"date": "2026-11-10", "country": "United States", "gmt": "13:30",
     "event": "US CPI Inflation Report (Oct)",
     "note_zh": "美国10月CPI通胀数据（08:30 ET），直接影响纳指与成长股估值",
     "note_en": "BLS Oct Consumer Price Index (08:30 ET), major driver for rates and tech multiples"},
    {"date": "2026-11-16", "country": "United States", "gmt": "21:00",
     "event": "SEC 13F Institutional Holdings Deadline (Q3)",
     "note_zh": "华尔街大型机构 Q3 13F 持仓披露截止日，关注巴菲特/顶级对冲基金对科技与芯片股调仓",
     "note_en": "Q3 13F institutional holdings filing deadline; reveals major fund positioning changes"},
    {"date": "2026-11-20", "country": "United States", "gmt": "21:00",
     "event": "US Monthly Options Expiration (OpEx)",
     "note_zh": "美股11月月度期权交割日（特别是 NVDA 财报当周 Gamma 敞口释放）",
     "note_en": "Monthly US equity & index options expiration (post-NVDA earnings week gamma reset)"},
    {"date": "2026-12-04", "country": "United States", "gmt": "13:30",
     "event": "US Nonfarm Payrolls & Unemployment Rate (Nov)",
     "note_zh": "美国11月非农就业数据（12月FOMC议息前最后一份就业报告）",
     "note_en": "BLS Nov Employment Situation (final jobs report ahead of Dec FOMC)"},
    {"date": "2026-12-09", "country": "United States", "gmt": "19:00",
     "event": "FOMC Rate Decision & SEP Dot Plot",
     "note_zh": "美联储12月利率决议 + 经济预测摘要（点阵图）+ 鲍威尔发布会",
     "note_en": "Fed rate decision, Summary of Economic Projections (dot plot) & Chair press conference"},
    {"date": "2026-12-10", "country": "United States", "gmt": "13:30",
     "event": "US CPI Inflation Report (Nov)",
     "note_zh": "美国11月CPI通胀报告（08:30 ET）",
     "note_en": "BLS Nov Consumer Price Index release (08:30 ET)"},
    {"date": "2026-12-18", "country": "United States", "gmt": "21:00",
     "event": "US Quadruple Witching (Quarterly OpEx)",
     "note_zh": "美股四巫日（股指期货/股指期权/个股期权季度集中交割，成交量与波动放大）",
     "note_en": "Quarterly index & equity options/futures expiration; elevated volume and rebalancing"},
    {"date": "2027-01-08", "country": "United States", "gmt": "13:30",
     "event": "US Nonfarm Payrolls & Unemployment Rate (Dec)",
     "note_zh": "美国12月非农就业报告（08:30 ET）",
     "note_en": "BLS Dec Employment Situation release (08:30 ET)"},
    {"date": "2027-01-13", "country": "United States", "gmt": "13:30",
     "event": "US CPI Inflation Report (Dec)",
     "note_zh": "美国12月CPI通胀报告（08:30 ET）",
     "note_en": "BLS Dec Consumer Price Index release (08:30 ET)"},
    {"date": "2027-01-27", "country": "United States", "gmt": "19:00",
     "event": "FOMC Interest Rate Decision",
     "note_zh": "美联储2027年首次利率决议与政策声明",
     "note_en": "First FOMC rate decision and policy statement of 2027"},
    {"date": "2027-02-16", "country": "United States", "gmt": "21:00",
     "event": "SEC 13F Institutional Holdings Deadline (Q4)",
     "note_zh": "机构 Q4 13F 持仓报告披露截止日",
     "note_en": "Q4 13F institutional holdings filing deadline"},
    {"date": "2027-03-17", "country": "United States", "gmt": "18:00",
     "event": "FOMC Rate Decision & SEP Dot Plot",
     "note_zh": "美联储3月利率决议 + 点阵图",
     "note_en": "March FOMC rate decision and SEP dot plot"},
    {"date": "2027-04-28", "country": "United States", "gmt": "18:00",
     "event": "FOMC Interest Rate Decision",
     "note_zh": "美联储4月利率决议与政策声明",
     "note_en": "April FOMC rate decision and policy statement"},
    {"date": "2027-06-09", "country": "United States", "gmt": "18:00",
     "event": "FOMC Rate Decision & SEP Dot Plot",
     "note_zh": "美联储6月利率决议 + 点阵图",
     "note_en": "June FOMC rate decision and SEP dot plot"},
    {"date": "2027-07-28", "country": "United States", "gmt": "18:00",
     "event": "FOMC Interest Rate Decision",
     "note_zh": "美联储7月利率决议与政策声明",
     "note_en": "July FOMC rate decision and policy statement"},
    {"date": "2027-09-15", "country": "United States", "gmt": "18:00",
     "event": "FOMC Rate Decision & SEP Dot Plot",
     "note_zh": "美联储9月利率决议 + 点阵图",
     "note_en": "September FOMC rate decision and SEP dot plot"},
    {"date": "2027-10-27", "country": "United States", "gmt": "18:00",
     "event": "FOMC Interest Rate Decision",
     "note_zh": "美联储10月利率决议与政策声明",
     "note_en": "October FOMC rate decision and policy statement"},
    {"date": "2027-12-08", "country": "United States", "gmt": "19:00",
     "event": "FOMC Rate Decision & SEP Dot Plot",
     "note_zh": "美联储12月利率决议 + 点阵图",
     "note_en": "December FOMC rate decision and SEP dot plot"},
]

# Verified semiconductor, AI & cloud conferences / investor summits (exact official dates & URLs).
OFFICIAL_INDUSTRY_CONFERENCES: List[Dict[str, Any]] = [
    {
        "id": "conf:sc26",
        "date": "2026-11-15",
        "date_label": "11/15–11/20",
        "kind": "product",
        "primary": "INTC",
        "direct_symbols": ["INTC", "NVDA", "AMD", "SMCI"],
        "affected_symbols": ["INTC", "NVDA", "AMD", "SMCI", "STX", "SKHY", "MU", "TSM"],
        "title_zh": "SC26 全球超算与数据中心算力大会 (Chicago)",
        "title_en": "SC26 Supercomputing & HPC Summit (Chicago)",
        "detail_zh": "英特尔展示 Xeon 6 / 数据中心加速路线图；NVIDIA、AMD、超微与高带宽存储/大容量盘厂商同台发布超算集群方案",
        "detail_en": "Intel Xeon 6 / data-center accelerator showcase alongside NVIDIA, AMD, Supermicro, HBM & enterprise storage vendors",
        "source_title": "SC26 Official Schedule",
        "source_url": "https://sc26.supercomputing.org",
    },
    {
        "id": "conf:ignite26",
        "date": "2026-11-17",
        "date_label": "11/17–11/20",
        "kind": "product",
        "primary": "MSFT",
        "direct_symbols": ["MSFT", "INTC", "AMD", "NVDA"],
        "affected_symbols": ["MSFT", "INTC", "AMD", "NVDA", "GOOGL", "ORCL"],
        "title_zh": "Microsoft Ignite 2026 全球技术大会 (旧金山)",
        "title_en": "Microsoft Ignite 2026 Conference (San Francisco)",
        "detail_zh": "微软发布企业级 Copilot+ AI PC 新部署（直接检验 Intel Core Ultra 商用换机需求）及 Azure AI 算力基建进展",
        "detail_en": "Enterprise Copilot+ AI PC rollout (key demand driver for Intel Core Ultra commercial refresh) & Azure AI silicon updates",
        "source_title": "Microsoft Ignite",
        "source_url": "https://ignite.microsoft.com",
    },
    {
        "id": "conf:reinvent26",
        "date": "2026-11-30",
        "date_label": "11/30–12/04",
        "kind": "product",
        "primary": "AMZN",
        "direct_symbols": ["AMZN", "INTC", "NVDA"],
        "affected_symbols": ["AMZN", "INTC", "NVDA", "AMD", "MRVL", "STX", "SKHY", "TSM"],
        "title_zh": "AWS re:Invent 2026 全球云计算大会 (拉斯维加斯)",
        "title_en": "AWS re:Invent 2026 Cloud & AI Conference (Las Vegas)",
        "detail_zh": "AWS 披露新一代云基础设施 Capex、与英特尔定制 Xeon 6 / 18A 代工芯片进展，以及大容量近线存储（STX）与 AI 训练集群需求",
        "detail_en": "AWS cloud capex roadmap, custom Intel Xeon 6 / 18A foundry collaboration updates, and hyperscale storage/AI cluster demand",
        "source_title": "AWS re:Invent",
        "source_url": "https://reinvent.awsevents.com",
    },
    {
        "id": "conf:ubs_tech26",
        "date": "2026-12-01",
        "date_label": "12/01–12/04",
        "kind": "corporate",
        "primary": "INTC",
        "direct_symbols": ["INTC", "NVDA", "MU", "AMD", "MSFT", "GOOGL", "ORCL"],
        "affected_symbols": ["INTC", "NVDA", "MU", "AMD", "MSFT", "GOOGL", "ORCL", "TSM", "SKHY"],
        "title_zh": "UBS 全球科技与 AI 投资者峰会（英特尔高管炉边谈话）",
        "title_en": "UBS Global Technology & AI Conference (Intel Fireside Chat)",
        "detail_zh": "英特尔年末最关键投行沟通窗口：管理层按惯例更新 Q4 季中毛利率、Intel 18A 良率爬坡、外部代工客户及 Altera 独立运营进展",
        "detail_en": "Key Q4 intra-quarter investor check-in: Intel management updates on 18A yields, foundry customer traction, margins & Altera",
        "source_title": "UBS Tech Conference / Intel IR",
        "source_url": "https://www.intc.com/news-events/ir-calendar",
    },
    {
        "id": "conf:barclays_tech26",
        "date": "2026-12-09",
        "date_label": "12/09–12/10",
        "kind": "corporate",
        "primary": "INTC",
        "direct_symbols": ["INTC", "STX", "WDC", "MU", "AMD", "AVGO"],
        "affected_symbols": ["INTC", "STX", "WDC", "MU", "AMD", "AVGO", "SKHY"],
        "title_zh": "Barclays 第24届全球科技投资者大会 (旧金山)",
        "title_en": "Barclays 24th Annual Global Technology Conference (SF)",
        "detail_zh": "半导体与存储（英特尔、希捷、美光、AMD）年末机构闭门/公开交流会，聚焦 PC/服务器库存水位与明年 Q1 订单能见度",
        "detail_en": "Year-end institutional tech summit featuring Intel, Seagate, Micron & AMD updates on PC/server inventory and Q1 order book",
        "source_title": "Barclays Tech Conference / Intel IR",
        "source_url": "https://www.intc.com/news-events/ir-calendar",
    },
    {
        "id": "conf:iedm26",
        "date": "2026-12-12",
        "date_label": "12/12–12/16",
        "kind": "product",
        "primary": "INTC",
        "direct_symbols": ["INTC", "TSM", "SKHY"],
        "affected_symbols": ["INTC", "TSM", "SKHY", "ASML", "AMAT", "LRCX", "KLAC", "MU"],
        "title_zh": "IEDM 2026 国际电子器件顶会：Intel 18A/14A vs 台积电 2nm 正面交锋",
        "title_en": "IEEE IEDM 2026: Intel 18A/14A vs TSMC 2nm/A16 Silicon Papers",
        "detail_zh": "全球晶圆制程最高工程峰会：英特尔披露 18A/14A (RibbonFET + PowerVia 背面供电) 实测电学/良率论文，直接验证代工翻身底牌",
        "detail_en": "Premier semiconductor node summit: Intel Foundry presents 18A/14A RibbonFET & PowerVia silicon data alongside TSMC 2nm/A16 & SK Hynix",
        "source_title": "IEEE IEDM 2026",
        "source_url": "https://www.ieee-iedm.org",
    },
    {
        "id": "conf:ces27",
        "date": "2027-01-06",
        "date_label": "01/06–01/09",
        "kind": "product",
        "primary": "INTC",
        "direct_symbols": ["INTC", "NVDA", "AMD"],
        "affected_symbols": ["INTC", "NVDA", "AMD", "QCOM", "AAPL", "TSM", "SKHY", "GOOGL"],
        "title_zh": "CES 2027 主题发布：英特尔自研 18A 芯片 Panther Lake 正式登场",
        "title_en": "CES 2027 Keynote: Intel Panther Lake (18A AI PC) Official Launch",
        "detail_zh": "英特尔开年头号产品催化剂：首款基于自研 18A 制程量产的客户端芯片 Panther Lake（Core Ultra 300 系列）与 OEM 整机阵容集中亮相",
        "detail_en": "Intel's flagship client catalyst: formal launch & OEM laptop lineup for Panther Lake, its first high-volume in-house 18A AI PC chip",
        "source_title": "CES 2027 Official",
        "source_url": "https://www.ces.tech",
    },
]

# Thematic / supply-chain groups used to map spillover events across ALL Holdings and Watchlist stocks.
SECTOR_GROUPS: Dict[str, Tuple[str, str, Set[str]]] = {
    "ai_chips": (
        "AI 芯片与算力链", "AI chips & accelerators",
        {"NVDA", "AMD", "AVGO", "TSM", "SKHY", "MU", "INTC", "SMCI", "ARM", "MRVL"},
    ),
    "foundry_equip": (
        "晶圆代工与设备链", "Foundry & chip equipment",
        {"TSM", "INTC", "ASML", "LRCX", "AMAT", "KLAC"},
    ),
    "memory_storage": (
        "HBM / 存储与数据盘", "Memory (HBM/DRAM) & storage",
        {"SKHY", "MU", "STX", "WDC", "SNDK", "NVDA", "TSM"},
    ),
    "hyperscale_capex": (
        "云厂商 AI Capex 链", "Hyperscaler AI capex & cloud",
        {"GOOGL", "MSFT", "AMZN", "META", "ORCL", "NVDA", "AVGO", "TSM", "SKHY", "STX", "INTC", "ANT"},
    ),
    "consumer_silicon": (
        "终端硬件与芯片链", "Consumer hardware & silicon",
        {"AAPL", "TSLA", "TSM", "INTC", "GOOGL", "QCOM"},
    ),
    "enterprise_ai": (
        "企业级 AI 与软件", "Enterprise AI & cloud software",
        {"PLTR", "ORCL", "MSFT", "GOOGL", "AMZN", "META", "ANT"},
    ),
    "crypto_risk": (
        "加密资产与高Beta风偏", "Crypto & high-beta liquidity",
        {"COIN", "TSLA", "PLTR", "QQQ"},
    ),
    "broad_etf": (
        "纳指/大盘权重传导", "Index & Nasdaq heavyweight",
        {"QQQ", "SPY", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA"},
    ),
}

COMPANY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "NVDA": ("nvda", "nvidia", "英伟达"),
    "AMD": ("amd", "advanced micro", "超威"),
    "AVGO": ("avgo", "broadcom", "博通"),
    "TSM": ("tsm", "tsmc", "taiwan semiconductor", "台积电"),
    "INTC": ("intc", "intel", "英特尔"),
    "SKHY": ("skhy", "sk hynix", "hynix", "海力士"),
    "MU": ("micron", "美光"),
    "STX": ("stx", "seagate", "希捷"),
    "WDC": ("wdc", "western digital", "西部数据"),
    "SNDK": ("sndk", "sandisk", "闪迪"),
    "ASML": ("asml", "阿斯麦"),
    "GOOGL": ("googl", "goog", "google", "alphabet", "waymo", "谷歌"),
    "MSFT": ("msft", "microsoft", "azure", "微软"),
    "AMZN": ("amzn", "amazon", "aws", "亚马逊"),
    "META": ("meta", "facebook", "instagram", "whatsapp"),
    "AAPL": ("aapl", "apple", "iphone", "苹果"),
    "TSLA": ("tsla", "tesla", "fsd", "robotaxi", "特斯拉"),
    "PLTR": ("pltr", "palantir"),
    "ORCL": ("orcl", "oracle", "甲骨文"),
    "COIN": ("coin", "coinbase"),
    "ANT": ("ant", "anthropic", "claude"),
    "SMCI": ("smci", "super micro", "supermicro", "超微"),
    "LRCX": ("lrcx", "lam research", "泛林"),
    "AMAT": ("amat", "applied materials", "应用材料"),
    "KLAC": ("klac", "kla"),
    "ARM": ("arm", "arm holdings"),
    "MRVL": ("mrvl", "marvell", "美满"),
    "QCOM": ("qcom", "qualcomm", "高通"),
}

_GENERIC_NAME_WORDS = {
    "the", "inc", "corp", "corporation", "company", "holdings", "holding", "group",
    "ltd", "limited", "plc", "nv", "adr", "class", "common", "stock", "ordinary",
    "shares", "technologies", "technology", "semiconductor", "international", "global",
    "american", "taiwan", "devices",
}


def _company_aliases(symbol: str, name: str = "") -> Tuple[str, ...]:
    sym = symbol.strip().upper()
    out: List[str] = list(COMPANY_ALIASES.get(sym, ()))
    if sym.lower() not in out:
        out.append(sym.lower())
    cleaned = re.sub(r"\s+(Common Stock|Class [A-C].*|Ordinary Shares.*)$", "", name or "", flags=re.I).strip()
    if cleaned:
        low = cleaned.lower()
        if low not in out and len(low) >= 3:
            out.append(low)
        for tok in re.findall(r"[a-z0-9]{4,}", low):
            if tok not in _GENERIC_NAME_WORDS and tok not in out:
                out.append(tok)
                break
    return tuple(out)


def _text_mentions_alias(text: str, alias: str) -> bool:
    low = (text or "").lower()
    a = (alias or "").lower().strip()
    if not a:
        return False
    if re.search(r"[\u4e00-\u9fff]", a):
        return a in low
    if len(a) <= 4 and " " not in a:
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", low))
    return a in low


FORWARD_HINT_RE = re.compile(
    r"\b(upcoming|schedule[ds]?|expect(?:s|ed)?|set to|plan(?:s|ning)? to|will |ahead of|preview|"
    r"conference|keynote|summit|investor day|analyst day|gtc|ces|computex|ignite|re:invent|reinvent|"
    r"launch|unveil|rollout|mass production|shipment|wafer|hbm[0-9e]*|"
    r"tariff|export (?:ban|control|curb|rule)|sanction|chips act|subsid|"
    r"antitrust|doj|ftc|trial|hearing|ruling|deadline|approval|"
    r"buyback|repurchase|acqui|merger|spin-?off|guidance|outlook|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"q[1-4]|202[6-9]|next week|next month)\b",
    re.I,
)

COUNTRY_FLAG = {
    "United States": "🇺🇸", "Euro Zone": "🇪🇺", "China": "🇨🇳", "Japan": "🇯🇵",
    "United Kingdom": "🇬🇧", "Germany": "🇩🇪", "South Korea": "🇰🇷", "Taiwan": "🇹🇼",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS collected_catalysts (
    id INTEGER PRIMARY KEY,
    dedupe_key TEXT NOT NULL UNIQUE,
    layer TEXT NOT NULL,                 -- 'L2_extracted' | 'L3_web'
    kind TEXT NOT NULL,                  -- 'product' | 'policy' | 'legal' | 'corporate' | 'analyst' | 'macro'
    symbol TEXT NOT NULL,                -- primary ticker or 'MACRO'
    affected_symbols TEXT NOT NULL,      -- JSON array of tickers affected
    event_date TEXT NOT NULL,            -- YYYY-MM-DD (exact or window start)
    date_precision TEXT NOT NULL DEFAULT 'exact',  -- 'exact' | 'approx'
    date_label TEXT,                     -- e.g. 'Mid-Nov 2026' when approx
    impact_level TEXT NOT NULL DEFAULT 'medium',
    title_zh TEXT NOT NULL,
    title_en TEXT NOT NULL,
    detail_zh TEXT NOT NULL,
    detail_en TEXT NOT NULL,
    source_title TEXT,
    source_url TEXT,
    collected_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_col_cat_date ON collected_catalysts(event_date);

CREATE TABLE IF NOT EXISTS catalyst_runs (
    layer TEXT PRIMARY KEY,
    last_started_at REAL,
    last_finished_at REAL,
    status TEXT,
    items_saved INTEGER DEFAULT 0,
    error TEXT
);

CREATE TABLE IF NOT EXISTS dismissed_catalysts (
    event_id TEXT PRIMARY KEY,
    event_sig TEXT NOT NULL,
    title TEXT,
    dismissed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_dismissed_sig ON dismissed_catalysts(event_sig);
"""

_collect_lock = threading.Lock()
_collecting: Dict[str, bool] = {"l2": False, "l3": False}
_feed_cache_lock = threading.Lock()
_feed_cache: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}


def invalidate_feed_cache(path: Optional[Path] = None) -> None:
    key_prefix = str(path or DB_PATH)
    with _feed_cache_lock:
        for k in [k for k in _feed_cache if k[0] == key_prefix]:
            _feed_cache.pop(k, None)


def _conn(path: Optional[Path] = None) -> sqlite3.Connection:
    pf.init_db(path)
    return connect_db(path, schema_tag="catalysts", schema_fn=lambda c: c.executescript(SCHEMA))


def _us_today() -> date:
    return datetime.now(NEW_YORK).date()


def _related_symbols(symbol: str, pool: Set[str]) -> Tuple[List[str], List[str], List[str]]:
    """Return (affected_pool_symbols, chain_labels_zh, chain_labels_en) for `symbol`."""
    rel: Set[str] = set()
    zh_labels: List[str] = []
    en_labels: List[str] = []
    for _, (l_zh, l_en, members) in SECTOR_GROUPS.items():
        if symbol in members:
            overlap = (members & pool) - {symbol}
            if overlap:
                rel |= overlap
                if l_zh not in zh_labels:
                    zh_labels.append(l_zh)
                    en_labels.append(l_en)
    return sorted(rel), zh_labels, en_labels


def _fmt_rev(val: Optional[float], currency: str = "USD") -> Optional[str]:
    if not val or val <= 0:
        return None
    sym = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "KRW": "₩", "TWD": "NT$", "HKD": "HK$"}.get(currency, f"{currency} ")
    if currency == "KRW" and val >= 1e12:
        return f"{sym}{val / 1e12:.2f}T"
    if currency == "TWD" and val >= 1e9:
        return f"{sym}{val / 1e9:.1f}B"
    if val >= 1e9:
        return f"{sym}{val / 1e9:.2f}B"
    if val >= 1e6:
        return f"{sym}{val / 1e6:.0f}M"
    return f"{sym}{val:,.0f}"


def _fmt_eps(val: Optional[float], currency: str = "USD") -> Optional[str]:
    if val is None:
        return None
    sym = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "KRW": "₩", "TWD": "NT$", "HKD": "HK$"}.get(currency, f"{currency} ")
    if currency == "KRW" and abs(val) >= 100:
        return f"{sym}{val:,.0f}"
    return f"{sym}{val:.2f}"


def _when_zh(when: Optional[str]) -> str:
    w = (when or "").lower()
    if "seoul" in w:
        return "美股盘后 / 首尔早盘"
    if "before" in w:
        return "盘前 (BMO)"
    if "after" in w:
        return "盘后 (AMC)"
    return "时间待定"


def _when_en(when: Optional[str]) -> str:
    w = (when or "").strip()
    if not w or w == "time not given":
        return "Time TBD"
    return w[0].upper() + w[1:]


def _cached_implied_move(symbol: str, on_date: date, price: Optional[float], path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    if not price or price <= 0 or symbol in PURE_ETFS:
        return None

    def fetch():
        return events.implied_move(symbol, on_date, price)

    try:
        return events._cache(path, f"implied:{symbol}:{on_date.isoformat()}", fetch, ttl=IMPLIED_TTL)
    except Exception:  # noqa: BLE001
        return None


def _norm_econ_name(name: str) -> str:
    s = re.sub(r"\s*\((?:MoM|YoY|QoQ|Prelim|Final|SA|NSA|Oct|Nov|Dec|Jan|Feb|Q[1-4]).*?\)", "", name or "", flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def _tsm_monthly_revenue_dates(start: date, end: date) -> List[date]:
    """TSMC reports monthly consolidated revenue on the 10th of each month (or next weekday if weekend)."""
    out: List[date] = []
    y, m = start.year, start.month
    while date(y, m, 1) <= end:
        d = date(y, m, 10)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        if start <= d <= end:
            out.append(d)
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return out


def _third_friday(year: int, month: int) -> date:
    d = date(year, month, 15)
    offset = (4 - d.weekday()) % 7
    return d + timedelta(days=offset)


def _generated_macro_schedule(start: date, end: date) -> List[Dict[str, Any]]:
    """Compute recurring structural market dates (Monthly OpEx / Quadruple Witching, quarterly 13F
    filing deadlines) dynamically so L1 never stops working after a static table expires."""
    out: List[Dict[str, Any]] = []
    y, m = start.year, start.month
    while date(y, m, 1) <= end:
        opex = _third_friday(y, m)
        if start <= opex <= end:
            if m in (3, 6, 9, 12):
                out.append({
                    "date": opex.isoformat(),
                    "country": "United States",
                    "gmt": "21:00",
                    "event": "US Quadruple Witching (Quarterly OpEx)",
                    "note_zh": "美股四巫日（股指期货/股指期权/个股期权季度集中交割，成交量与波动放大）",
                    "note_en": "Quarterly index & equity options/futures expiration; elevated volume and rebalancing",
                })
            else:
                out.append({
                    "date": opex.isoformat(),
                    "country": "United States",
                    "gmt": "21:00",
                    "event": "US Monthly Options Expiration (OpEx)",
                    "note_zh": "美股月度期权交割日（Gamma 敞口与做市商对冲再平衡）",
                    "note_en": "Monthly US equity & index options expiration (gamma reset & dealer rebalancing)",
                })
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1

    f13_specs = (
        ("Q4", 2, 14),
        ("Q1", 5, 15),
        ("Q2", 8, 14),
        ("Q3", 11, 14),
    )
    for yr in range(start.year - 1, end.year + 2):
        for q_label, f_m, f_d in f13_specs:
            d = date(yr, f_m, f_d)
            while d.weekday() >= 5:
                d += timedelta(days=1)
            if start <= d <= end:
                out.append({
                    "date": d.isoformat(),
                    "country": "United States",
                    "gmt": "21:00",
                    "event": f"SEC 13F Institutional Holdings Deadline ({q_label})",
                    "note_zh": f"华尔街大型机构 {q_label} 13F 持仓披露截止日，关注顶级对冲基金科技与芯片调仓",
                    "note_en": f"{q_label} 13F institutional holdings filing deadline; reveals major fund positioning changes",
                })
    return out


_TRACKING_QS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "oc", "ref", "src", "gclid", "fbclid", "mc_cid", "mc_eid",
}


def _clip_label(text: str, max_len: int = 64) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len]
    min_keep = int(max_len * 0.6)
    for sep in (" ", ";", ",", "/", "|", "；", "，"):
        idx = cut.rfind(sep)
        if idx >= min_keep:
            cut = cut[:idx]
            break
    return cut.rstrip(" ,;/|；，-") + "…"


def _canonical_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        p = urllib.parse.urlsplit(raw)
    except ValueError:
        return raw.rstrip("/")
    scheme = (p.scheme or "https").lower()
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = ""
    if p.port and not ((scheme == "https" and p.port == 443) or (scheme == "http" and p.port == 80)):
        port = f":{p.port}"
    path = re.sub(r"/+$", "", p.path or "")
    qs_pairs = urllib.parse.parse_qsl(p.query, keep_blank_values=False)
    kept_qs = [(k, v) for k, v in qs_pairs if k.lower() not in _TRACKING_QS]
    query = urllib.parse.urlencode(sorted(kept_qs))
    netloc = f"{host}{port}" if host else p.netloc.lower()
    return urllib.parse.urlunsplit((scheme, netloc, path, query, ""))


def _url_domain(url: str) -> str:
    try:
        host = (urllib.parse.urlsplit(url or "").hostname or "").lower()
        return host[4:] if host.startswith("www.") else host
    except ValueError:
        return ""


_TOKEN_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "will", "into", "over", "after", "before",
    "under", "about", "stock", "stocks", "shares", "news", "report", "reports", "event", "events",
    "market", "markets", "says", "said", "expected", "expect", "ahead", "set", "start", "begin",
    "2025", "2026", "2027", "2028", "jan", "january", "feb", "february", "mar", "march",
    "apr", "april", "may", "jun", "june", "jul", "july", "aug", "august", "sep", "sept",
    "september", "oct", "october", "nov", "november", "dec", "december",
    "mon", "tue", "wed", "thu", "fri", "sat", "sun", "today", "tomorrow", "week", "month",
    "main", "site", "sites", "venue", "satellite", "satellites", "edition", "annual",
    "las", "vegas", "sydney", "atlanta", "paris", "chicago", "tokyo", "san", "francisco",
}


def _topic_tokens(title_en: str, title_zh: str = "") -> Set[str]:
    en_low = (title_en or "").lower()
    toks = {
        t for t in re.findall(r"[a-z0-9]{3,}|\b(?:ai|ev|uk|eu|us|q[1-4])\b", en_low)
        if t not in _TOKEN_STOPWORDS
    }
    zh_clean = re.sub(r"[^\u4e00-\u9fff]", "", title_zh or "")
    for i in range(max(0, len(zh_clean) - 1)):
        bi = zh_clean[i: i + 2]
        if bi not in {"宣布", "公布", "发布", "大会", "举行", "开始", "预计", "可能", "将于", "重要"}:
            toks.add(bi)
    return toks


def _event_signature(symbol: str, ev_date: str, title_en: str, title_zh: str = "") -> str:
    toks = sorted(_topic_tokens(title_en, title_zh))[:6]
    raw = f"{symbol.upper()}|{ev_date[:7]}|{' '.join(toks)}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


_CONF_ANCHOR_RE = re.compile(
    r"(neurips|ces\b|barclays.*tech|semicon\s*japan|microsoft\s*ignite|aws\s*re:?invent|"
    r"\bsc2[6-9]\b|iedm|gtc\b|computex|48d|section\s*301|approved\s*ic\s*designer|"
    r"foundry\s*due[- ]diligence|eu\s*dma|nasdaq-?100.*reconstitution|monthly.*(?:consolidated\s*)?revenue)",
    re.I,
)


def _conference_anchor(text: str) -> Optional[str]:
    m = _CONF_ANCHOR_RE.search(text or "")
    if not m:
        return None
    s = re.sub(r"[^a-z0-9]+", "", m.group(1).lower())
    if s in {"foundryduediligence", "approvedicdesigner"}:
        return "bis_ic_designer"
    if "barclays" in s:
        return "barclays_tech"
    if "monthly" in s and "revenue" in s:
        return "tsm_monthly_rev"
    return s


def _distinct_conf_subject(title: str, conf_anchor: str) -> Set[str]:
    """Tokens describing WHO/WHAT within a multi-track conference (excluding generic conf words)."""
    toks = _topic_tokens(title)
    conf_words = {"neurips", "ces", "conference", "keynote", "launch", "summit", "global", "tech",
                  "technology", "barclays", "ignite", "reinvent", "iedm", "semicon", "japan", "sphere",
                  "flagship", "multi", "session", "talk", "media", "telecommunications", "day", "show"}
    return {t for t in toks if t not in conf_words and not t.startswith(conf_anchor[:4])}


def _is_semantic_duplicate(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    da_s = str(a.get("date") or a.get("event_date") or "")[:10]
    db_s = str(b.get("date") or b.get("event_date") or "")[:10]
    try:
        day_diff = abs((date.fromisoformat(da_s) - date.fromisoformat(db_s)).days)
    except ValueError:
        return False

    title_a = f"{a.get('title_en') or ''} {a.get('title_zh') or ''}"
    title_b = f"{b.get('title_en') or ''} {b.get('title_zh') or ''}"
    anch_a = _conference_anchor(title_a)
    anch_b = _conference_anchor(title_b)

    max_gap = 5 if (anch_a and anch_a == anch_b == "tsm_monthly_rev") or (
        a.get("kind") == "earnings" or b.get("kind") == "earnings"
    ) else 3
    if day_diff > max_gap:
        return False

    sym_a = (a.get("symbol") or "").upper()
    sym_b = (b.get("symbol") or "").upper()
    ta = _topic_tokens(a.get("title_en") or "", a.get("title_zh") or "")
    tb = _topic_tokens(b.get("title_en") or "", b.get("title_zh") or "")
    overlap = len(ta & tb)
    min_len = min(len(ta), len(tb))
    jaccard = (overlap / len(ta | tb)) if (ta and tb) else 0.0
    is_static_conf = str(a.get("id") or "").startswith("conf:") or str(b.get("id") or "").startswith("conf:")

    # Two L1 calendar events of the same non-conference kind (e.g. different econ releases sharing
    # Nasdaq's economic-calendar URL) should only merge on genuine high title overlap, never URL.
    url_a = _canonical_url(a.get("source_url") or "")
    url_b = _canonical_url(b.get("source_url") or "")
    both_l2_l3 = (a.get("layer") != "L1_calendar" and b.get("layer") != "L1_calendar")
    if both_l2_l3 and url_a and url_a == url_b and sym_a == sym_b and overlap >= 2:
        return True

    if sym_a == sym_b:
        if anch_a and anch_a == anch_b:
            sub_a = _distinct_conf_subject(a.get("title_en") or "", anch_a)
            sub_b = _distinct_conf_subject(b.get("title_en") or "", anch_b)
            # Keep distinct company sub-events under the same conference (e.g. Panther Lake vs Lenovo Tech World)
            if sub_a and sub_b and not (sub_a & sub_b) and not is_static_conf:
                return False
            return True
        if min_len >= 2 and overlap / min_len >= 0.55:
            return True
        if overlap >= 4 or jaccard >= 0.45:
            return True
        return False

    # Cross-symbol dedupe: collapse MACRO <-> Ticker duplicates, or static conference cards covered by L2/L3,
    # or identical multi-site conference announcements without distinct speakers.
    if "MACRO" in (sym_a, sym_b):
        if anch_a and anch_a == anch_b:
            sub_a = _distinct_conf_subject(a.get("title_en") or "", anch_a)
            sub_b = _distinct_conf_subject(b.get("title_en") or "", anch_b)
            if not sub_a or not sub_b or (sub_a & sub_b) or (min_len >= 2 and overlap / min_len >= 0.5):
                return True
        if min_len >= 3 and overlap / min_len >= 0.65:
            return True
        return False

    if anch_a and anch_a == anch_b:
        sub_a = _distinct_conf_subject(a.get("title_en") or "", anch_a)
        sub_b = _distinct_conf_subject(b.get("title_en") or "", anch_b)
        if is_static_conf and (not sub_a or not sub_b or (sub_a & sub_b) or (min_len >= 2 and overlap / min_len >= 0.4)):
            return True
        # Two different tickers sharing exact same generic conference (e.g. NVDA & GOOGL both titled "NeurIPS 2026")
        if not sub_a and not sub_b:
            return True
        if sub_a == sub_b and overlap >= 2:
            return True
    return False


def _event_priority(ev: Dict[str, Any]) -> Tuple[int, int, int, int, int, str]:
    layer = ev.get("layer") or ""
    ev_id = str(ev.get("id") or "")
    if layer == "L1_calendar" and not ev_id.startswith("conf:"):
        tier = 0
    elif layer == "L3_web":
        tier = 1
    elif layer == "L2_extracted":
        tier = 2
    else:
        tier = 3
    return (
        tier,
        0 if ev.get("date_precision") == "exact" else 1,
        0 if ev.get("impact_level") == "high" else 1,
        0 if (ev.get("symbol") or "MACRO") != "MACRO" else 1,
        -len(ev.get("detail_en") or ""),
        str(ev.get("date") or ev.get("event_date") or ""),
    )


def _dedupe_events(
    ev_list: List[Dict[str, Any]],
    pool_set: Optional[Set[str]] = None,
    held_set: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    pool_set = pool_set or set()
    held_set = held_set or set()
    ordered = sorted((dict(e) for e in ev_list), key=_event_priority)
    winners: List[Dict[str, Any]] = []

    def _src_obj(ev: Dict[str, Any]) -> Optional[Dict[str, str]]:
        u = (ev.get("source_url") or "").strip()
        t = (ev.get("source_title") or "").strip()
        if not (u or t):
            return None
        return {
            "title": t or u,
            "url": u,
            "layer": ev.get("layer") or "",
            "date": str(ev.get("date") or ev.get("event_date") or ""),
        }

    for ev in ordered:
        matched: Optional[Dict[str, Any]] = None
        for w in winners:
            if _is_semantic_duplicate(w, ev):
                matched = w
                break
        if matched is None:
            s0 = _src_obj(ev)
            ev["sources"] = [s0] if s0 else []
            ev["source_count"] = len(ev["sources"])
            winners.append(ev)
            continue

        # Merge metadata & sources into winner
        aff = list(matched.get("affected_symbols") or [])
        for s in ([ev.get("symbol")] if ev.get("symbol") and ev.get("symbol") != "MACRO" else []) + list(ev.get("affected_symbols") or []):
            if s and (not pool_set or s in pool_set) and s not in aff:
                aff.append(s)
        matched["affected_symbols"] = aff
        if held_set:
            matched["related_holdings"] = [s for s in aff if s in held_set]
        if ev.get("direct_symbols"):
            ds = list(matched.get("direct_symbols") or [])
            for s in ev["direct_symbols"]:
                if s not in ds:
                    ds.append(s)
            matched["direct_symbols"] = ds
        if ev.get("impact_level") == "high":
            matched["impact_level"] = "high"

        s_new = _src_obj(ev)
        if s_new:
            seen_urls = {_canonical_url(s.get("url") or "") or s.get("title") for s in matched["sources"]}
            sig = _canonical_url(s_new["url"]) or s_new["title"]
            if sig and sig not in seen_urls:
                matched["sources"].append(s_new)
                matched["source_count"] = len(matched["sources"])
                if not matched.get("source_url") and s_new["url"]:
                    matched["source_url"] = s_new["url"]
                    matched["source_title"] = s_new["title"]

    for w in winners:
        d_s = str(w.get("date") or w.get("event_date") or "")[:10]
        w["event_sig"] = _event_signature(w.get("symbol") or "MACRO", d_s, w.get("title_en") or "", w.get("title_zh") or "")
    return winners


# ---------------------------------------------------------------- Layer 2 Feeds: Google News RSS + SEC EDGAR + Mongo

def fetch_google_news_rss(query: str, max_items: int = 8, path: Optional[Path] = None, cache_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """Fetch forward-looking articles from Google News RSS (free, no key)."""
    def fetch():
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
        req = urllib.request.Request(url, headers=RSS_HEADERS)
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = resp.read()
        root = ET.fromstring(raw)
        rows = []
        for it in root.findall("./channel/item")[:max_items]:
            title = (it.findtext("title") or "").strip()
            link = (it.findtext("link") or "").strip()
            pub = (it.findtext("pubDate") or "").strip()
            src_el = it.find("source")
            src_name = (src_el.text.strip() if src_el is not None and src_el.text else "") or "Google News"
            pub_iso = ""
            if pub:
                try:
                    pub_iso = parsedate_to_datetime(pub).strftime("%Y-%m-%d")
                except Exception:  # noqa: BLE001
                    pub_iso = pub[:16]
            if title and link:
                rows.append({"title": title, "url": link, "date": pub_iso, "source": src_name})
        return rows

    if cache_key:
        try:
            return events._cache(path, cache_key, fetch, ttl=RSS_TTL)
        except Exception:  # noqa: BLE001
            return []
    try:
        return fetch()
    except Exception:  # noqa: BLE001
        return []


def _sec_cik_map(path: Optional[Path] = None) -> Dict[str, str]:
    def fetch():
        req = urllib.request.Request("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            str(v.get("ticker") or "").upper(): f"{int(v['cik_str']):010d}"
            for v in (data or {}).values()
            if v.get("ticker") and v.get("cik_str") is not None
        }

    try:
        return events._cache(path, "sec:company_tickers", fetch, ttl=SEC_TICKERS_TTL)
    except Exception:  # noqa: BLE001
        return {}


def fetch_sec_recent_filings(symbol: str, cik_map: Dict[str, str], since_days: int = 14, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Recent SEC 8-K / 6-K material event filings for `symbol`."""
    sym = symbol.upper()
    cik = cik_map.get(sym)
    if not cik or sym in PURE_ETFS:
        return []

    def fetch():
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        req = urllib.request.Request(url, headers=SEC_HEADERS)
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        recent = (data.get("filings") or {}).get("recent") or {}
        forms = recent.get("form") or []
        dates = recent.get("filingDate") or []
        accs = recent.get("accessionNumber") or []
        docs = recent.get("primaryDocument") or []
        items_list = recent.get("items") or []
        out = []
        for i in range(min(30, len(forms))):
            f = forms[i]
            if f not in ("8-K", "6-K"):
                continue
            fdate = dates[i] if i < len(dates) else ""
            raw_items = str(items_list[i] if i < len(items_list) else "")
            item_codes = [c.strip() for c in raw_items.split(",") if c.strip()]
            # Skip generic / routine filings without material forward corporate items
            if not item_codes or set(item_codes) <= SEC_ROUTINE_ONLY_ITEMS:
                continue
            acc_clean = (accs[i] if i < len(accs) else "").replace("-", "")
            doc_name = docs[i] if i < len(docs) else ""
            cik_int = str(int(cik))
            filing_url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{doc_name}"
                if acc_clean and doc_name
                else f"https://www.sec.gov/edgar/browse/?CIK={cik}"
            )
            out.append({
                "symbol": sym,
                "form": f,
                "date": fdate,
                "items": item_codes,
                "url": filing_url,
                "source": "SEC EDGAR",
            })
            if len(out) >= 3:
                break
        return out

    try:
        rows = events._cache(path, f"sec:filings:{sym}", fetch, ttl=SEC_FILINGS_TTL)
    except Exception:  # noqa: BLE001
        return []
    cutoff = (_us_today() - timedelta(days=since_days)).isoformat()
    # The title is built from the item codes on every read, so a cached filing picks up new labels.
    return [{**r, "title": f"{sym} SEC {r.get('form')} Filing: {sec_text(r.get('form') or '', r.get('items') or [])[0]}"}
            for r in rows if (r.get("date") or "") >= cutoff]


def sec_text(form: str, items: List[str]) -> Tuple[str, str]:
    """(English, Chinese) description of a filing from its item codes alone."""
    labels = [SEC_ITEM_LABELS.get(c, f"Item {c}") for c in items if c != "9.01"]
    if not labels:
        return ("Foreign Issuer Report (6-K)", "外国发行人报告 (6-K)") if form == "6-K" else ("Current Report (8-K)", "临时报告 (8-K)")
    pairs = [re.match(r"^(.*?)(?: \((.*)\))?$", lab).groups() for lab in labels]
    return "; ".join(en for en, _ in pairs), "；".join(zh or en for en, zh in pairs)


def _get_llm(temperature: float = 0.15):
    for mod_name in ("main", "__main__"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "get_chat_llm"):
            return mod.get_chat_llm(temperature=temperature)
    parent = str(Path(__file__).resolve().parents[1])
    if parent not in sys.path:
        sys.path.insert(0, parent)
    import main as main_mod
    return main_mod.get_chat_llm(temperature=temperature)


def _record_run(layer: str, status: str, started: float, saved: int = 0, error: Optional[str] = None, path: Optional[Path] = None) -> None:
    conn = _conn(path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO catalyst_runs(layer, last_started_at, last_finished_at, status, items_saved, error) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (layer, started, time.time() if status != "running" else None, status, saved, error),
        )
        conn.commit()
    finally:
        conn.close()


def _upsert_collected(rows: List[Dict[str, Any]], layer: str, today: date, path: Optional[Path] = None) -> int:
    conn = _conn(path)
    saved = 0
    now = time.time()
    stale_days = L3_STALE_DAYS if layer == "L3_web" else L2_STALE_DAYS
    try:
        # Prune stale events already past today - 1 day
        conn.execute("DELETE FROM collected_catalysts WHERE event_date < ?", ((today - timedelta(days=1)).isoformat(),))
        if rows:
            # Prune stale unrefreshed rows for this layer when a fresh batch lands
            conn.execute(
                "DELETE FROM collected_catalysts WHERE layer = ? AND collected_at < ?",
                (layer, now - stale_days * 86400),
            )
        for r in rows:
            conn.execute(
                "INSERT OR REPLACE INTO collected_catalysts("
                "dedupe_key, layer, kind, symbol, affected_symbols, event_date, date_precision, date_label, "
                "impact_level, title_zh, title_en, detail_zh, detail_en, source_title, source_url, collected_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    r["dedupe_key"], layer, r["kind"], r["symbol"],
                    json.dumps(r.get("affected_symbols") or []),
                    r["event_date"], r.get("date_precision") or "exact", r.get("date_label") or "",
                    r.get("impact_level") or "medium",
                    r["title_zh"], r["title_en"], r["detail_zh"], r["detail_en"],
                    r.get("source_title") or "", r.get("source_url") or "", now,
                ),
            )
            saved += 1
        conn.commit()
    finally:
        conn.close()
    invalidate_feed_cache(path)
    return saved


def dismiss_catalyst(event_id: str, event_sig: str = "", title: str = "", path: Optional[Path] = None) -> Dict[str, Any]:
    eid = (event_id or "").strip()
    if not eid:
        raise ValueError("event_id is required")
    sig = (event_sig or "").strip() or eid
    conn = _conn(path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO dismissed_catalysts(event_id, event_sig, title, dismissed_at) VALUES (?, ?, ?, ?)",
            (eid, sig, (title or "")[:120], time.time()),
        )
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM dismissed_catalysts").fetchone()[0]
    finally:
        conn.close()
    invalidate_feed_cache(path)
    return {"dismissed": eid, "dismissed_count": total}


def undismiss_catalyst(event_id: str = "", clear_all: bool = False, path: Optional[Path] = None) -> Dict[str, Any]:
    conn = _conn(path)
    try:
        if clear_all:
            conn.execute("DELETE FROM dismissed_catalysts")
        elif (event_id or "").strip():
            conn.execute("DELETE FROM dismissed_catalysts WHERE event_id = ? OR event_sig = ?", (event_id.strip(), event_id.strip()))
        else:
            raise ValueError("event_id or clear_all=True is required")
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM dismissed_catalysts").fetchone()[0]
    finally:
        conn.close()
    invalidate_feed_cache(path)
    return {"dismissed_count": total}


def _load_dismissed(path: Optional[Path] = None) -> Tuple[Set[str], Set[str]]:
    conn = _conn(path)
    try:
        rows = conn.execute("SELECT event_id, event_sig FROM dismissed_catalysts").fetchall()
    finally:
        conn.close()
    ids = {r["event_id"] for r in rows if r["event_id"]}
    sigs = {r["event_sig"] for r in rows if r["event_sig"]}
    return ids, sigs


def _is_routine_sec_row(row: Dict[str, Any]) -> bool:
    src = row.get("source_title") or ""
    ten = row.get("title_en") or ""
    if "SEC EDGAR" not in src and " 8-K:" not in ten and " 6-K:" not in ten:
        return False
    # Drop filings whose only description is 8.01 / 5.07 / 5.03 / 7.01 / generic 6-K or empty 8-K
    return bool(re.search(
        r":\s*(?:Other Material Events|Shareholder Vote Results|Foreign Issuer Report \(6-K\)|Current Report \(8-K\)|"
        r"Bylaws or Charter Amendment|Regulation FD Disclosure)\s*$",
        ten,
        re.I,
    ))


def cleanup_collected_db(path: Optional[Path] = None, today: Optional[date] = None) -> Dict[str, int]:
    """One-time / periodic maintenance on `collected_catalysts`: purge expired events, routine
    SEC noise, clickbait / low-quality domain rows, and collapse semantic duplicates in-place."""
    cur = today or _us_today()
    cutoff = (cur - timedelta(days=1)).isoformat()
    conn = _conn(path)
    try:
        raw_rows = [dict(r) for r in conn.execute("SELECT * FROM collected_catalysts ORDER BY collected_at DESC, id ASC").fetchall()]
        before = len(raw_rows)
        kept_candidates: List[Dict[str, Any]] = []
        for r in raw_rows:
            if (r.get("event_date") or "") < cutoff:
                continue
            if _is_routine_sec_row(r):
                continue
            if CLICKBAIT_TITLE_RE.search(r.get("title_en") or "") or _url_domain(r.get("source_url") or "") in LOW_QUALITY_DOMAINS:
                continue
            # Also drop obvious L2 cross-ticker mismatches stored prior to alias grounding
            if r.get("layer") == "L2_extracted" and "rivian" in (r.get("title_en") or "").lower() and r.get("symbol") == "TSLA":
                continue
            r["affected_symbols"] = json.loads(r["affected_symbols"]) if r.get("affected_symbols") else []
            kept_candidates.append(r)

        deduped = _dedupe_events(kept_candidates)
        keep_ids = {r["id"] for r in deduped if "id" in r}
        delete_ids = [r["id"] for r in raw_rows if r["id"] not in keep_ids]
        if delete_ids:
            conn.executemany("DELETE FROM collected_catalysts WHERE id = ?", [(i,) for i in delete_ids])
            conn.commit()
        after = len(keep_ids)
    finally:
        conn.close()
    invalidate_feed_cache(path)
    return {"before": before, "after": after, "removed": before - after}


# Checks on extracted events (2026-11-02). The local model sees a headline only (Layer 2, and Layer 3
# when Claude is unavailable) and used to fill the gaps itself: an "iPhone 16 launch" from a headline
# about iPhone estimates, a mid-November date for a headline that gave none, five differently worded
# events from one article. Such an event is now kept only when its headline backs both its date and
# the model numbers / versions in its title. Claude's web sweep is checked on its date label.
_MONTH_RE = re.compile(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
                       r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b", re.I)
_MAY_RE = re.compile(r"\bmay\s+\d{1,2}\b|\b(?:in|mid-?|early|late|end of)\s+may\b", re.I)   # "may" the month, not the verb
_RELATIVE_DATE_RE = re.compile(r"\b(today|tonight|tomorrow|this week|next week|this month|next month|"
                               r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|\b\d{1,2}/\d{1,2}\b", re.I)
_YEAR_OR_CN_DATE_RE = re.compile(r"\b20\d\d\b|\d+\s*(?:月|日|号|年)")
_CODE_TOKEN_RE = re.compile(r"[A-Za-z]*\d+[A-Za-z0-9]*")
L2_MAX_SOURCE_AGE_DAYS = 21       # older items are dropped: the feeds sometimes return last year's article
L2_RELATIVE_DATE_DAYS = 2         # "next week" is relative to the article, so only a fresh one can place it


def _months_named(text: str) -> Set[int]:
    names = [m.group(1)[:3].lower() for m in _MONTH_RE.finditer(text)] + (["may"] if _MAY_RE.search(text) else [])
    order = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
    return {order.index(n) + 1 for n in names}


def _unbacked_tokens(text: str, headline: str) -> List[str]:
    """Model numbers / versions in an extracted title (iPhone 16, M6, Q4) that the headline does not
    carry; years and Chinese dates are the event's date, checked separately."""
    h = headline.lower()
    return [t for t in _CODE_TOKEN_RE.findall(_YEAR_OR_CN_DATE_RE.sub(" ", text))
            if not re.search(r"(?<![a-z0-9])" + re.escape(t.lower()) + r"(?![a-z0-9])", h)]


def _headline_vet(
    obj: Dict[str, Any],
    item: Dict[str, Any],
    start_d: date,
    end_d: date,
    symbol_aliases: Optional[Tuple[str, ...]] = None,
) -> Optional[Tuple[str, str, str]]:
    """(event_date, date_precision, date_label) for an extracted event its source backs, else None."""
    headline = item.get("title") or ""
    try:
        ev: Optional[date] = date.fromisoformat(str(obj.get("event_date") or "")[:10])
    except ValueError:
        ev = None
    precision = "approx" if obj.get("date_precision") == "approx" else "exact"
    label = _clip_label(str(obj.get("date_label") or ""), 64)
    if item.get("source") == "SEC EDGAR":          # a filing acts from now unless it names a date ahead
        if ev and start_d <= ev <= end_d:          # (its title is rebuilt from the item labels)
            return ev.isoformat(), precision, label
        return start_d.isoformat(), "approx", "近期催化 / Active catalyst"
    if _url_domain(item.get("url") or "") in LOW_QUALITY_DOMAINS:
        return None
    if CLICKBAIT_TITLE_RE.search(headline) or CLICKBAIT_TITLE_RE.search(str(obj.get("title_en") or "")):
        return None
    if symbol_aliases and not any(_text_mentions_alias(headline, a) for a in symbol_aliases):
        return None
    if any(_unbacked_tokens(str(obj.get(f) or ""), headline) for f in ("title_en", "title_zh")):
        return None
    if ev is None or not (start_d <= ev <= end_d):  # past events are dropped, not moved to today
        return None
    quote = re.sub(r"\s+", " ", str(obj.get("date_quote") or "")).strip().lower()
    if not quote or quote not in re.sub(r"\s+", " ", headline).lower():
        return None
    months = _months_named(quote)
    if months:
        return (ev.isoformat(), precision, label) if ev.month in months else None
    if not _RELATIVE_DATE_RE.search(quote):
        return None
    try:
        fresh = date.fromisoformat((item.get("published") or "")[:10]) >= start_d - timedelta(days=L2_RELATIVE_DATE_DAYS)
    except ValueError:
        fresh = False
    return (ev.isoformat(), precision, label) if fresh else None


_ESTIMATE_RE = re.compile(r"\best\b|estimat|估", re.I)
_MOVED_RE = re.compile(r"\boriginal(?:ly)?\b|postponed|extended to|delayed to|原定|已延|延至|推迟至", re.I)


def _web_event_kept(obj: Dict[str, Any], ev: date) -> bool:
    """An event from Claude's web sweep: not one already moved to another date ("original deadline,
    now extended to..."), and an approximate date only inside a month its label names, never one
    it estimates ("Early Dec (est. appeal window)", "Q4 2026")."""
    if _MOVED_RE.search(" ".join(str(obj.get(k) or "") for k in ("title_en", "title_zh", "date_label"))):
        return False
    if obj.get("date_precision") != "approx":
        return True
    label = str(obj.get("date_label") or "")
    return not _ESTIMATE_RE.search(label) and ev.month in _months_named(label)


def _l3_key(sym: str, url: str, ev_date: str) -> str:
    """Keyed by canonical source URL and date, not wording: a later sweep replaces it."""
    norm_u = _canonical_url(url) or url
    return f"L3:{sym}:src:{hashlib.sha1(f'{norm_u}|{ev_date}'.encode()).hexdigest()[:16]}"


def collect_l2_extracted(days: int = 45, path: Optional[Path] = None, today: Optional[date] = None) -> int:
    """Layer 2: Pull Google News forward RSS + SEC 8-K/6-K + MongoDB news for every Holding & Watchlist
    symbol, and use the local LLM to extract structured upcoming catalysts into `collected_catalysts`."""
    started = time.time()
    _record_run("L2_extracted", "running", started, path=path)
    start_d = today or _us_today()
    end_d = start_d + timedelta(days=days)

    try:
        st = pf.get_state(path=path, cached_quotes=True)
        held_syms = [h["symbol"] for h in pf.followed(st)]
        watch_syms = [w["symbol"] for w in st.get("watchlist") or [] if w["symbol"] not in held_syms]
        all_syms = held_syms + watch_syms
        if not all_syms:
            _record_run("L2_extracted", "done", started, 0, path=path)
            return 0

        names: Dict[str, str] = {}
        for row in (st.get("holdings") or []) + (st.get("watchlist") or []):
            q = row.get("quote") or {}
            if q.get("name"):
                names[row["symbol"]] = re.sub(r"\s+(Common Stock|Class [A-C].*|Ordinary Shares.*)$", "", q["name"], flags=re.I)

        stock_syms = [s for s in all_syms if s not in PURE_ETFS]
        cik_map = _sec_cik_map(path)

        # 1. Gather Google News forward RSS + SEC filings concurrently in a single pool
        semi_syms = SECTOR_GROUPS["ai_chips"][2] | SECTOR_GROUPS["foundry_equip"][2] | SECTOR_GROUPS["memory_storage"][2]
        crypto_syms = SECTOR_GROUPS["crypto_risk"][2]

        def _pull_rss(sym: str) -> Tuple[str, List[Dict[str, Any]]]:
            co = names.get(sym, "")
            term = f'"{sym}" OR "{co}"' if co and len(co) >= 3 else f'"{sym}"'
            extra = ""
            if sym in semi_syms:
                extra = " OR foundry OR HBM4 OR HBM3E OR CoWoS OR wafer OR node"
            elif sym in crypto_syms:
                extra = " OR ETF OR SEC OR custody OR stablecoin OR FSD OR Robotaxi"
            else:
                extra = " OR AI OR cloud OR antitrust OR DOJ OR EU"
            q = f'({term}) (upcoming OR conference OR keynote OR launch OR "investor day" OR tariff OR "export control" OR "CHIPS Act" OR antitrust OR ruling{extra}) -"why" -"stock fell" when:14d'
            return sym, fetch_google_news_rss(q, max_items=8, path=path, cache_key=f"gnrss:fwd3:{sym}")

        def _pull_sec(sym: str) -> Tuple[str, List[Dict[str, Any]]]:
            return sym, fetch_sec_recent_filings(sym, cik_map, since_days=14, path=path)

        with ThreadPoolExecutor(max_workers=8) as pool:
            rss_futs = {pool.submit(_pull_rss, s): s for s in stock_syms}
            sec_futs = {pool.submit(_pull_sec, s): s for s in stock_syms}
            rss_map = {s: f.result()[1] for f, s in rss_futs.items()}
            sec_map = {s: f.result()[1] for f, s in sec_futs.items()}

        # 2. Gather recent MongoDB news_articles with forward hints
        mongo_map: Dict[str, List[Dict[str, Any]]] = {}
        try:
            mongo_map = news_store.recent_news(stock_syms, days=7, per_symbol=6)
        except Exception:  # noqa: BLE001
            mongo_map = {}

        parent = str(Path(__file__).resolve().parents[1])
        if parent not in sys.path:
            sys.path.insert(0, parent)
        try:
            from injection_guard import screen
        except Exception:  # noqa: BLE001
            screen = lambda s: type("S", (), {"text": s})()

        candidates: List[Dict[str, Any]] = []
        seen_titles: Set[str] = set()
        for sym in stock_syms:
            per_sym = 0
            for item in (rss_map.get(sym) or []) + (mongo_map.get(sym) or []) + (sec_map.get(sym) or []):
                sc = screen((item.get("title") or "").strip())
                if sc.flags:
                    print(f"[catalysts] L2 injection flags={sc.flags} symbol={sym}")
                title = sc.text
                t_key = f"{sym}:{title[:60].lower()}"
                if not title or t_key in seen_titles:
                    continue
                if item.get("source") != "SEC EDGAR":
                    if not FORWARD_HINT_RE.search(title):
                        continue
                    if CLICKBAIT_TITLE_RE.search(title) or _url_domain(item.get("url") or "") in LOW_QUALITY_DOMAINS:
                        continue
                if LAW_FIRM_AD_RE.search(title):
                    continue
                pub =(item.get("date") or item.get("time_utc") or "")[:10]
                try:
                    if date.fromisoformat(pub) < start_d - timedelta(days=L2_MAX_SOURCE_AGE_DAYS):
                        continue
                except ValueError:
                    pass
                seen_titles.add(t_key)
                candidates.append({
                    "symbol": sym,
                    "published": (item.get("date") or item.get("time_utc") or "")[:10],
                    "title": title,
                    "source": item.get("source") or "News",
                    "url": item.get("url") or "",
                    "form": item.get("form") or "",
                    "items": item.get("items") or [],
                })
                per_sym += 1
                if per_sym >= 5:
                    break

        if not candidates:
            _record_run("L2_extracted", "done", started, 0, path=path)
            return 0

        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        llm = _get_llm(temperature=0.1)
        model_name = str(getattr(llm, "model_name", "") or getattr(llm, "model", "") or "")

        valid_universe = set(all_syms) | {"MACRO"}
        extracted_rows: List[Dict[str, Any]] = []
        used_sources: Set[Tuple[int, int]] = set()   # (batch, source_id): one event per headline

        # Process in compact batches of 18 headlines per call so the local 9B model stays crisp and fast.
        batch_size = 18
        for b_start in range(0, min(len(candidates), 90), batch_size):
            batch = candidates[b_start: b_start + batch_size]
            lines = [
                f"[{i}] symbol={c['symbol']} | pub={c['published']} | src={c['source']} | {c['title']}"
                for i, c in enumerate(batch, 1)
            ]
            sys_prompt = f"""You extract UPCOMING stock catalysts & material corporate/policy events from financial headlines & SEC filings.
Today is {start_d.isoformat()}. Target window: {start_d.isoformat()} to {end_d.isoformat()}.
Valid portfolio symbols: {', '.join(all_syms)}.

Rules:
1. Extract ONLY events that (a) happen in the future within [{start_d.isoformat()}, {end_d.isoformat()}] (conferences, product launches, keynotes, investor days, court/antitrust hearings, tariff/export-control deadlines, scheduled announcements), OR (b) are newly filed SEC 8-K/6-K corporate actions or major forward guidance/policy shifts published in the last 7 days with ongoing forward impact.
2. SKIP routine past price commentary ("Why X rose 3% today", "Top stocks to buy") AND skip plain "X sets Q3 earnings call date" announcements (scheduled earnings dates are already in Layer 1).
3. The date must come from the headline itself. Copy the words of the headline that state it (e.g. "November 18", "next week", "in December") into `date_quote`, exactly as written. If the headline states no date, month or day, SKIP it: never estimate or guess a date. With an exact day set `date_precision` = "exact"; with only a month or window (e.g. "mid-November") set an `event_date` inside that month within [{start_d.isoformat()}, {end_d.isoformat()}], `date_precision` = "approx" and `date_label` (e.g. "2026-11 中旬 / Mid-Nov"). For an SEC 8-K / 6-K with immediate forward impact, use `{start_d.isoformat()}`, `date_precision` = "approx", `date_label` = "近期催化 / Active catalyst", `date_quote` = "".
4. Use only facts in the headline: do not add product names, model numbers, versions or people it does not state. For an SEC filing, describe only what its item labels say (e.g. a debt issue is not a merger), and do not mention items it does not list.
5. Deduplicate: emit at most ONE object per headline and per distinct real-world event.
6. Output ONLY a valid JSON array (or `[]` if none qualify):
[
  {{
    "source_id": <int 1..{len(batch)}>,
    "symbol": "<primary ticker from valid symbols>",
    "affected_symbols": ["<other affected tickers from valid symbols>"],
    "kind": "product|policy|legal|corporate|analyst",
    "event_date": "YYYY-MM-DD",
    "date_quote": "<the headline's own words stating the date>",
    "date_precision": "exact|approx",
    "date_label": "<optional label>",
    "impact_level": "high|medium",
    "title_zh": "<concise Chinese event title, <= 32 chars>",
    "title_en": "<concise English event title, <= 12 words>",
    "detail_zh": "<1 sentence in Chinese on how/why it impacts the stock>",
    "detail_en": "<1 sentence in English on how/why it impacts the stock>"
  }}
]"""
            msgs = [SystemMessage(content=sys_prompt), HumanMessage(content="CANDIDATES:\n" + "\n".join(lines))]
            if "qwen" in model_name.lower():
                msgs.append(AIMessage(content="<think>\n\n</think>\n\n"))
            raw_out = (llm.invoke(msgs).content or "").strip()
            raw_out = re.sub(r"^<think>.*?</think>\s*", "", raw_out, flags=re.S)
            s_idx, e_idx = raw_out.find("["), raw_out.rfind("]")
            if s_idx < 0 or e_idx <= s_idx:
                continue
            try:
                parsed = json.loads(raw_out[s_idx: e_idx + 1])
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, list):
                continue

            for obj in parsed:
                if not isinstance(obj, dict):
                    continue
                try:
                    sid = int(obj.get("source_id") or 0)
                except (TypeError, ValueError):
                    sid = 0
                if not (1 <= sid <= len(batch)) or (b_start, sid) in used_sources:
                    continue
                src_item = batch[sid - 1]
                sym = str(obj.get("symbol") or src_item["symbol"]).upper().strip()
                if sym not in valid_universe:
                    sym = src_item["symbol"]
                aliases = None if (src_item["source"] == "SEC EDGAR" or sym == "MACRO") else _company_aliases(sym, names.get(sym, ""))
                vetted = _headline_vet(obj, src_item, start_d, end_d, symbol_aliases=aliases)
                if vetted is None:
                    continue
                used_sources.add((b_start, sid))
                ev_date_str, precision, date_label = vetted
                kind = str(obj.get("kind") or "corporate").lower()
                if kind not in ("product", "policy", "legal", "corporate", "analyst", "macro"):
                    kind = "corporate"
                t_zh = str(obj.get("title_zh") or "").strip()
                t_en = str(obj.get("title_en") or "").strip()
                if not t_zh and not t_en:
                    continue
                t_zh = t_zh or t_en
                t_en = t_en or t_zh
                d_zh = str(obj.get("detail_zh") or src_item["title"])
                d_en = str(obj.get("detail_en") or src_item["title"])
                impact_lvl = "high" if obj.get("impact_level") == "high" else "medium"
                if src_item["source"] == "SEC EDGAR":
                    # Told what each item is, the model still wrote "may involve a merger" for a debt
                    # issue: a filing is described by its item labels alone.
                    en, zh = sec_text(src_item["form"], src_item["items"])
                    t_en, t_zh = f"{src_item['symbol']} {src_item['form']}: {en}", f"{src_item['symbol']} {src_item['form']}：{zh}"
                    d_en, d_zh = f"Filed items: {en}. Read the filing for its terms.", f"公告事项：{zh}。具体条款见公告原文。"
                    impact_lvl = "high" if (set(src_item.get("items") or []) & SEC_CRITICAL_ITEMS) else "medium"
                aff = [s.upper() for s in (obj.get("affected_symbols") or []) if isinstance(s, str) and s.upper() in valid_universe]
                if sym != "MACRO" and sym not in aff:
                    aff = [sym] + aff
                # Keyed by the canonical article URL, not the model's wording: a later run replaces this one.
                norm_src_url = _canonical_url(src_item["url"]) or src_item["url"]
                src_sig = hashlib.sha1((norm_src_url or src_item["title"]).encode()).hexdigest()[:16]
                extracted_rows.append({
                    "dedupe_key": f"L2:{src_item['symbol']}:src:{src_sig}",
                    "kind": kind,
                    "symbol": sym,
                    "affected_symbols": aff,
                    "event_date": ev_date_str,
                    "date_precision": precision,
                    "date_label": date_label,
                    "impact_level": impact_lvl,
                    "title_zh": t_zh[:80],
                    "title_en": t_en[:100],
                    "detail_zh": d_zh[:220],
                    "detail_en": d_en[:240],
                    "source_title": f"{src_item['source']}: {src_item['title'][:80]}",
                    "source_url": src_item["url"],
                    "layer": "L2_extracted",
                })

        extracted_rows = _dedupe_events(extracted_rows)
        saved = _upsert_collected(extracted_rows, "L2_extracted", start_d, path=path)
        _record_run("L2_extracted", "done", started, saved, path=path)
        return saved
    except Exception as e:  # noqa: BLE001
        _record_run("L2_extracted", "failed", started, 0, f"{type(e).__name__}: {e}"[:500], path=path)
        raise



def _collect_l3_thematic_web_fallback(
    all_syms: List[str],
    start_d: date,
    end_d: date,
    path: Optional[Path] = None,
) -> int:
    """When Claude CLI hits weekly quota or is absent, run 8 cross-market thematic web discovery
    queries (conferences, semiconductor nodes/HBM, tariffs/export controls, antitrust trials,
    product roadmaps) and extract structured L3_web catalysts with local LLM."""
    m1 = start_d.strftime("%B")
    m2 = end_d.strftime("%B")
    yr = end_d.year
    month_terms = f"{m1} OR {m2}" if m1 != m2 else m1
    thematic_queries = [
        f'("GTC" OR "Computex" OR "CES {yr}" OR "Microsoft Ignite" OR "AWS re:Invent" OR "NeurIPS" OR "Barclays" OR "Investor Day") (AI OR chip OR keynote OR {month_terms})',
        '("TSMC" OR "SK Hynix" OR "Micron" OR "ASML" OR "SanDisk") ("HBM4" OR "2nm" OR "CoWoS" OR "Arizona" OR "investor day" OR conference OR NAND) when:14d',
        '("export control" OR "tariff" OR "CHIPS Act" OR "BIS" OR "Section 301") ("TSMC" OR "NVIDIA" OR "Intel" OR "SK Hynix" OR "AMD" OR "ASML") when:14d',
        '("antitrust" OR "DOJ" OR "remedies" OR "trial" OR "ruling" OR "EU" OR "DMA") ("Google" OR "Apple" OR "Meta" OR "Microsoft" OR "Amazon" OR "NVIDIA") when:14d',
        '("Seagate" OR "Western Digital" OR "HAMR" OR "data center storage" OR "HBM3E") (shipment OR qualification OR launch OR capacity OR conference) when:14d',
        '("Intel" OR "INTC") ("18A" OR "14A" OR "Panther Lake" OR "Clearwater Forest" OR "Intel Foundry" OR "Altera" OR "CHIPS Act" OR "Ohio" OR "Arizona") when:14d',
        '("Blackwell" OR "Rubin" OR "MI350" OR "MI400" OR "TPU" OR "HBM4") (launch OR shipment OR keynote OR event) when:14d',
        '("Tesla" OR "Robotaxi" OR "FSD" OR "Anthropic" OR "Palantir" OR "Coinbase" OR "Oracle") (event OR regulatory OR deadline OR conference OR launch OR lock-up) when:14d',
        '("Federal Reserve" OR "FOMC" OR "Treasury" OR "tariff") ("semiconductors" OR "Big Tech" OR "Nasdaq") when:7d',
    ]

    def _pull_theme(idx_q: Tuple[int, str]) -> List[Dict[str, Any]]:
        idx, q = idx_q
        return fetch_google_news_rss(q, max_items=7, path=path, cache_key=f"gnrss:l3theme2:{idx}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        nested = list(pool.map(_pull_theme, enumerate(thematic_queries)))

    parent = str(Path(__file__).resolve().parents[1])
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        from injection_guard import screen
    except Exception:  # noqa: BLE001
        screen = lambda s: type("S", (), {"text": s})()

    items: List[Dict[str, Any]] = []
    seen_u: Set[str] = set()
    for sub_l in nested:
        for it in sub_l:
            u = it.get("url") or ""
            sc = screen((it.get("title") or "").strip())
            if sc.flags:
                print(f"[catalysts] L3 injection flags={sc.flags} url={u[:80]}")
            t = sc.text
            norm_u = _canonical_url(u) or u
            if (
                not t
                or not u
                or norm_u in seen_u
                or LAW_FIRM_AD_RE.search(t)
                or CLICKBAIT_TITLE_RE.search(t)
                or _url_domain(u) in LOW_QUALITY_DOMAINS
            ):
                continue
            seen_u.add(norm_u)
            items.append({"published": (it.get("date") or "")[:10], "title": t, "source": it.get("source") or "Web", "url": u})

    if not items:
        return 0

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    llm = _get_llm(temperature=0.1)
    model_name = str(getattr(llm, "model_name", "") or getattr(llm, "model", "") or "")
    valid_universe = set(all_syms) | {"MACRO"}
    rows: List[Dict[str, Any]] = []
    used_sources: Set[Tuple[int, int]] = set()

    for b_start in range(0, min(len(items), 48), 16):
        batch = items[b_start: b_start + 16]
        lines = [f"[{i}] pub={x['published']} | src={x['source']} | {x['title']}" for i, x in enumerate(batch, 1)]
        sys_p = f"""You are a cross-market equity catalyst scout building Layer 3 (Web Thematic Discovery).
Today is {start_d.isoformat()}. Window: {start_d.isoformat()} to {end_d.isoformat()}.
Portfolio & Watchlist tickers: {', '.join(all_syms)} (or use "MACRO" for market-wide policy/macro catalysts).

Extract ONLY genuine upcoming or active forward-looking catalysts (industry conferences like Ignite/SC26/re:Invent/CES, product/node/HBM launches, export-control/tariff rules, antitrust/court rulings, major capex/supply-chain catalysts).
SKIP plain quarterly earnings date announcements and routine stock price recaps.
The date must come from the headline itself: copy the headline's words that state it (e.g. "November 18", "in December") into `date_quote`, exactly as written. If the headline states no date or month, SKIP it: never estimate a date. Use only facts in the headline (no product names, model numbers or people it does not state).
Output ONLY a JSON array:
[
  {{
    "source_id": <int 1..{len(batch)}>,
    "symbol": "<primary ticker from list or MACRO>",
    "affected_symbols": ["<all impacted tickers from list>"],
    "kind": "product|policy|legal|corporate|macro",
    "event_date": "YYYY-MM-DD",
    "date_quote": "<the headline's own words stating the date>",
    "date_precision": "exact|approx",
    "date_label": "<optional window label>",
    "impact_level": "high|medium",
    "title_zh": "<concise Chinese title <= 34 chars>",
    "title_en": "<concise English title <= 14 words>",
    "detail_zh": "<1 sentence Chinese explanation of stock/supply-chain impact>",
    "detail_en": "<1 sentence English explanation of stock/supply-chain impact>"
  }}
]"""
        msgs = [SystemMessage(content=sys_p), HumanMessage(content="WEB_RESULTS:\n" + "\n".join(lines))]
        if "qwen" in model_name.lower():
            msgs.append(AIMessage(content="<think>\n\n</think>\n\n"))
        raw_out = re.sub(r"^<think>.*?</think>\s*", "", (llm.invoke(msgs).content or "").strip(), flags=re.S)
        s_i, e_i = raw_out.find("["), raw_out.rfind("]")
        if s_i < 0 or e_i <= s_i:
            continue
        try:
            parsed = json.loads(raw_out[s_i: e_i + 1])
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, list):
            continue
        for obj in parsed:
            if not isinstance(obj, dict):
                continue
            try:
                sid = int(obj.get("source_id") or 0)
            except (TypeError, ValueError):
                sid = 0
            if not (1 <= sid <= len(batch)) or (b_start, sid) in used_sources:
                continue
            src = batch[sid - 1]
            sym = str(obj.get("symbol") or "").upper().strip()
            if sym not in valid_universe:
                continue
            vetted = _headline_vet(obj, src, start_d, end_d + timedelta(days=15))
            if vetted is None:
                continue
            used_sources.add((b_start, sid))
            ev_date_str, precision, date_label = vetted
            kind = str(obj.get("kind") or "corporate").lower()
            if kind not in ("product", "policy", "legal", "corporate", "analyst", "macro"):
                kind = "corporate"
            t_zh = str(obj.get("title_zh") or "").strip()
            t_en = str(obj.get("title_en") or "").strip()
            if not (t_zh or t_en):
                continue
            aff = [s.upper() for s in (obj.get("affected_symbols") or []) if isinstance(s, str) and s.upper() in valid_universe]
            if sym != "MACRO" and sym not in aff:
                aff = [sym] + aff
            rows.append({
                "dedupe_key": _l3_key(sym, src["url"], ev_date_str),
                "kind": kind,
                "symbol": sym,
                "affected_symbols": aff,
                "event_date": ev_date_str,
                "date_precision": precision,
                "date_label": date_label,
                "impact_level": "high" if obj.get("impact_level") == "high" else "medium",
                "title_zh": (t_zh or t_en)[:80],
                "title_en": (t_en or t_zh)[:100],
                "detail_zh": str(obj.get("detail_zh") or src["title"])[:240],
                "detail_en": str(obj.get("detail_en") or src["title"])[:260],
                "source_title": f"{src['source']}: {src['title'][:75]}",
                "source_url": src["url"],
                "layer": "L3_web",
            })

    rows = _dedupe_events(rows)
    return _upsert_collected(rows, "L3_web", start_d, path=path)


def collect_l3_web(days: int = 45, path: Optional[Path] = None, today: Optional[date] = None) -> int:
    """Layer 3: Use Claude CLI with live WebSearch to sweep upcoming 45-day non-calendar catalysts
    (conferences, product launches, regulatory/antitrust/tariff dates, Investor Days) for Holdings & Watchlist."""
    from . import briefs
    started = time.time()
    _record_run("L3_web", "running", started, path=path)
    start_d = today or _us_today()
    end_d = start_d + timedelta(days=days)

    try:
        st = pf.get_state(path=path, cached_quotes=True)
        held_syms = [h["symbol"] for h in pf.followed(st)]
        watch_syms = [w["symbol"] for w in st.get("watchlist") or [] if w["symbol"] not in held_syms]
        all_syms = held_syms + watch_syms
        if not all_syms:
            _record_run("L3_web", "done", started, 0, path=path)
            return 0
        if not briefs.find_claude():
            saved_fb = _collect_l3_thematic_web_fallback(all_syms, start_d, end_d, path=path)
            _record_run("L3_web", "done", started, saved_fb, path=path)
            return saved_fb

        prompt = f"""You are building a forward-looking Catalyst Calendar for a US tech/equity portfolio from {start_d.isoformat()} to {end_d.isoformat()}.
Holdings: {', '.join(held_syms)}
Watchlist: {', '.join(watch_syms)}

Note: Standard quarterly earnings dates, regular dividends, FOMC meetings, and BLS CPI/NFP dates are ALREADY collected in Layer 1.
Use WebSearch (6 to 10 focused searches) to find NON-EARNINGS upcoming catalysts in [{start_d.isoformat()}, {end_d.isoformat()}] affecting these stocks:
1. Industry conferences, developer summits & keynotes (e.g. GTC, Computex, Microsoft Ignite, AWS re:Invent, CES, NeurIPS, Barclays Tech Summit, Investor/Analyst Days, product launch events)
2. Regulatory, antitrust, court & trade/tariff milestones (e.g. DOJ/EU antitrust hearings or remedies on GOOGL/AAPL/META/NVDA, US BIS semiconductor export control rules, CHIPS Act awards, China/US tariff deadlines)
3. Major supply-chain / product roadmap milestones (e.g. Blackwell/Rubin shipments, HBM3E/HBM4 qualification or pricing, foundry node milestones).

Dates: use only a date or month your source states. If it gives only a quarter or season ("Q4", "fall") or nothing, or you would have to estimate it, leave the event out. Leave out deadlines that have already been moved, postponed or cancelled, and law-firm class-action "lead plaintiff deadline" notices.

Reply with ONLY JSON lines between =====EVENTS===== and =====END===== (8 to 18 verified events; every item MUST include a real https:// source_url you found):
=====EVENTS=====
{{"symbol": "<primary ticker from Holdings/Watchlist or MACRO>", "affected_symbols": ["<tickers>"], "kind": "product|policy|legal|corporate", "event_date": "YYYY-MM-DD", "date_precision": "exact|approx", "date_label": "<e.g. Nov 18-22 or Mid-Nov>", "impact_level": "high|medium", "title_zh": "<Chinese title>", "title_en": "<English title>", "detail_zh": "<Chinese impact explanation>", "detail_en": "<English impact explanation>", "source_title": "<Publisher / Page title>", "source_url": "https://..."}}
=====END=====
"""
        try:
            out = briefs.run_claude(prompt)
        except Exception as claude_exc:  # noqa: BLE001
            print(f"[catalysts] Claude CLI unavailable/limited ({claude_exc}); running thematic web RSS + LLM sweep for L3")
            saved_fb = _collect_l3_thematic_web_fallback(all_syms, start_d, end_d, path=path)
            _record_run("L3_web", "done", started, saved_fb, path=path)
            return saved_fb
        raw = out.get("result") or ""
        m = re.search(r"=====EVENTS=====(.*?)=====END=====", raw, flags=re.S)
        body = m.group(1) if m else raw
        valid_universe = set(all_syms) | {"MACRO"}

        parent = str(Path(__file__).resolve().parents[1])
        if parent not in sys.path:
            sys.path.insert(0, parent)
        try:
            from injection_guard import screen
        except Exception:  # noqa: BLE001
            screen = lambda s: type("S", (), {"text": s, "flags": []})()

        def _guard(val: Any) -> str:
            sc = screen(str(val or "").strip())
            if getattr(sc, "flags", None):
                print(f"[catalysts] L3 Claude injection flags={sc.flags}")
            return sc.text

        rows: List[Dict[str, Any]] = []
        for line in body.splitlines():
            line = line.strip().rstrip(",")
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            sym = str(obj.get("symbol") or "").upper().strip()
            if sym not in valid_universe:
                continue
            ev_date_str = str(obj.get("event_date") or "")[:10]
            try:
                ev_d = date.fromisoformat(ev_date_str)
            except ValueError:
                continue
            if not (start_d <= ev_d <= end_d + timedelta(days=15)) or not _web_event_kept(obj, ev_d):
                continue
            url = str(obj.get("source_url") or "").strip()
            if not url.startswith("http") or _url_domain(url) in LOW_QUALITY_DOMAINS:
                continue
            t_zh = _guard(obj.get("title_zh"))
            t_en = _guard(obj.get("title_en"))
            src_title = _guard(obj.get("source_title") or "Web source")
            combo = f"{t_en} {src_title}"
            if LAW_FIRM_AD_RE.search(combo) or CLICKBAIT_TITLE_RE.search(t_en):
                continue
            kind = str(obj.get("kind") or "corporate").lower()
            if kind not in ("product", "policy", "legal", "corporate", "analyst", "macro"):
                kind = "corporate"
            if not (t_zh or t_en):
                continue
            d_zh = _guard(obj.get("detail_zh")) or t_zh or t_en
            d_en = _guard(obj.get("detail_en")) or t_en or t_zh
            aff = [s.upper() for s in (obj.get("affected_symbols") or []) if isinstance(s, str) and s.upper() in valid_universe]
            if sym != "MACRO" and sym not in aff:
                aff = [sym] + aff
            rows.append({
                "dedupe_key": _l3_key(sym, url, ev_date_str),
                "kind": kind,
                "symbol": sym,
                "affected_symbols": aff,
                "event_date": ev_date_str,
                "date_precision": "approx" if obj.get("date_precision") == "approx" else "exact",
                "date_label": _clip_label(str(obj.get("date_label") or ""), 64),
                "impact_level": "high" if obj.get("impact_level") == "high" else "medium",
                "title_zh": (t_zh or t_en)[:80],
                "title_en": (t_en or t_zh)[:100],
                "detail_zh": d_zh[:240],
                "detail_en": d_en[:260],
                "source_title": src_title[:90],
                "source_url": url,
                "layer": "L3_web",
            })

        rows = _dedupe_events(rows)
        saved = _upsert_collected(rows, "L3_web", start_d, path=path)
        _record_run("L3_web", "done", started, saved, path=path)
        return saved
    except Exception as e:  # noqa: BLE001
        _record_run("L3_web", "failed", started, 0, f"{type(e).__name__}: {e}"[:500], path=path)
        raise


def trigger_collection(layer: str = "l2", days: int = 45, path: Optional[Path] = None) -> Dict[str, Any]:
    """Start Layer 2, Layer 3, or both (`all`) in background daemon threads without blocking."""
    targets = ["l2", "l3"] if layer == "all" else (["l3"] if layer == "l3" else ["l2"])
    started_layers: List[str] = []
    with _collect_lock:
        for t in targets:
            if _collecting.get(t):
                continue
            _collecting[t] = True
            started_layers.append(t)

            def _runner(which: str = t):
                try:
                    if which == "l2":
                        collect_l2_extracted(days=days, path=path)
                    else:
                        collect_l3_web(days=days, path=path)
                except Exception as exc:  # noqa: BLE001
                    print(f"[catalysts] {which} collection failed: {exc}")
                finally:
                    with _collect_lock:
                        _collecting[which] = False

            threading.Thread(target=_runner, name=f"catalysts-{t}", daemon=True).start()

    return {"started": started_layers, "layers": collection_status(path)}


def collection_status(path: Optional[Path] = None) -> Dict[str, Any]:
    conn = _conn(path)
    try:
        runs = {r["layer"]: dict(r) for r in conn.execute("SELECT * FROM catalyst_runs").fetchall()}
        counts = {
            r[0]: r[1]
            for r in conn.execute("SELECT layer, COUNT(*) FROM collected_catalysts GROUP BY layer").fetchall()
        }
    finally:
        conn.close()
    from . import briefs
    return {
        "L2_extracted": {
            **(runs.get("L2_extracted") or {}),
            "running": bool(_collecting.get("l2")),
            "stored_count": counts.get("L2_extracted", 0),
        },
        "L3_web": {
            **(runs.get("L3_web") or {}),
            "running": bool(_collecting.get("l3")),
            "stored_count": counts.get("L3_web", 0),
            "claude_available": bool(briefs.find_claude()),
        },
    }


def run_due(path: Optional[Path] = None) -> None:
    """Called once a minute by `markets/background.py` to keep Layer 2 and Layer 3 pre-collected."""
    st = collection_status(path)
    now = time.time()

    l2 = st["L2_extracted"]
    l2_last = l2.get("last_finished_at") or l2.get("last_started_at") or 0
    if not l2["running"] and now - l2_last >= L2_INTERVAL:
        trigger_collection("l2", days=45, path=path)

    l3 = st["L3_web"]
    l3_last = l3.get("last_finished_at") or l3.get("last_started_at") or 0
    dub_now = datetime.fromtimestamp(now, DUBLIN)
    if (
        not l3["running"]
        and dub_now.weekday() < 5
        and dub_now.time() >= L3_AT_DUBLIN
        and now - l3_last >= L3_INTERVAL
    ):
        trigger_collection("l3", days=45, path=path)


def _stored_catalysts(start: date, end: date, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    conn = _conn(path)
    try:
        rows = conn.execute(
            "SELECT * FROM collected_catalysts WHERE event_date >= ? AND event_date <= ? ORDER BY event_date ASC, id ASC",
            (start.isoformat(), end.isoformat()),
        ).fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["affected_symbols"] = json.loads(d["affected_symbols"]) if d.get("affected_symbols") else []
        out.append(d)
    return out


# ---------------------------------------------------------------- Unified 3-Layer Feed + Per-Stock View

def upcoming_feed(
    scope: str = "all",
    days: int = 30,
    symbols: Optional[List[str]] = None,
    include_bellwethers: bool = True,
    force: bool = False,
    path: Optional[Path] = None,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Return all 3 layers of upcoming events + per-stock breakdown for every Holding & Watchlist stock."""
    days = max(3, min(int(days or 30), 180))
    scope = scope if scope in ("all", "holdings", "watchlist") else "all"
    start = today or _us_today()
    end = start + timedelta(days=days)

    if force:
        invalidate_feed_cache(path)
        conn = pf._conn(path)
        try:
            conn.execute("DELETE FROM calendar_cache WHERE fetched_at < ?", (time.time() - 60,))
            conn.commit()
        except Exception:  # noqa: BLE001
            pass
        finally:
            conn.close()

    st = pf.get_state(path=path, cached_quotes=True)
    held_rows = pf.followed(st)
    watch_rows = st.get("watchlist") or []

    held_map: Dict[str, Dict[str, Any]] = {h["symbol"]: h for h in held_rows}
    watch_map: Dict[str, Dict[str, Any]] = {w["symbol"]: w for w in watch_rows if w["symbol"] not in held_map}
    held_set = set(held_map)
    watch_set = set(watch_map)
    pool_set = held_set | watch_set

    symbols_meta: List[Dict[str, Any]] = []
    for h in held_rows:
        q = h.get("quote") or {}
        symbols_meta.append({
            "symbol": h["symbol"],
            "name": q.get("name") or h["symbol"],
            "bucket": "held",
            "quantity": round(h.get("quantity") or 0, 6),
            "weight_pct": round(h["weight"], 1) if h.get("weight") is not None else None,
            "unrealized_pct": round(h["unrealized_pct"], 2) if h.get("unrealized_pct") is not None else None,
            "price": q.get("price"),
            "day_change_pct": round(h["day_change_pct"], 2) if h.get("day_change_pct") is not None else None,
        })
    for w in watch_rows:
        if w["symbol"] in held_set:
            continue
        q = w.get("quote") or {}
        symbols_meta.append({
            "symbol": w["symbol"],
            "name": q.get("name") or w["symbol"],
            "bucket": "watchlist",
            "quantity": 0,
            "weight_pct": None,
            "unrealized_pct": None,
            "price": q.get("price"),
            "day_change_pct": round(w["day_change_pct"], 2) if w.get("day_change_pct") is not None else None,
        })

    if scope == "holdings":
        active_syms = list(held_map)
    elif scope == "watchlist":
        active_syms = list(watch_map)
    else:
        active_syms = list(held_map) + list(watch_map)

    explicit_filter: Optional[Set[str]] = None
    if symbols:
        cleaned = {s.strip().upper() for s in symbols if s and s.strip()}
        if cleaned:
            explicit_filter = cleaned
            active_syms = [s for s in active_syms if s in cleaned] or sorted(cleaned)

    active_set = set(active_syms)
    bellwether_only: Set[str] = set()
    if include_bellwethers and not explicit_filter:
        bellwether_only = set(events.BELLWETHERS) - pool_set

    def _db_rev() -> Tuple[Any, ...]:
        conn = _conn(path)
        try:
            c_row = conn.execute("SELECT COUNT(*), COALESCE(MAX(collected_at), 0) FROM collected_catalysts").fetchone()
            d_row = conn.execute("SELECT COUNT(*), COALESCE(MAX(dismissed_at), 0) FROM dismissed_catalysts").fetchone()
            return (c_row[0], c_row[1], d_row[0], d_row[1])
        finally:
            conn.close()

    pool_sig = (tuple(sorted(held_set)), tuple(sorted(watch_set)))
    cache_key = (
        str(path or DB_PATH),
        start.isoformat(),
        days,
        bool(include_bellwethers and not explicit_filter),
        pool_sig,
        _db_rev(),
    )
    cached_base: Optional[Dict[str, Any]] = None
    if not force:
        with _feed_cache_lock:
            entry = _feed_cache.get(cache_key)
            if entry and (time.time() - entry[0]) < FEED_CACHE_TTL:
                cached_base = entry[1]

    if cached_base is not None:
        all_events = cached_base["all_events"]
        per_stock = cached_base["per_stock"]
        gaps = cached_base["gaps"]
        dismissed_count = cached_base["dismissed_count"]
        calendar_coverage_days = cached_base["calendar_coverage_days"]
    else:
        prices: Dict[str, Optional[float]] = {m["symbol"]: m["price"] for m in symbols_meta}
        names: Dict[str, str] = {m["symbol"]: m["name"] for m in symbols_meta}
        for b_sym, (b_name, _) in events.BELLWETHERS.items():
            names.setdefault(b_sym, b_name)

        gaps = []
        all_events = []

        weekdays: List[date] = []
        cur = start
        while cur <= end:
            if cur.weekday() < 5:
                weekdays.append(cur)
            cur += timedelta(days=1)

        near_weekdays = weekdays[:25]
        calendar_coverage_days = len(near_weekdays)
        all_stock_syms = [s for s in (list(held_map) + list(watch_map) + sorted(bellwether_only)) if s not in PURE_ETFS]

        def _safe_earnings_on(d: date):
            try:
                return d, events.earnings_on(d, path)
            except Exception as e:  # noqa: BLE001
                gaps.append(f"nasdaq earnings {d}: {e}")
                return d, []

        def _safe_fh(sym: str):
            try:
                return sym, events.finnhub_earnings(sym, start, end, path)
            except Exception as e:  # noqa: BLE001
                gaps.append(f"finnhub {sym}: {e}")
                return sym, []

        def _safe_div(sym: str):
            try:
                return sym, events.dividends_for(sym, path=path)
            except Exception:  # noqa: BLE001
                return sym, []

        def _safe_splits(d: date):
            try:
                return events.splits_on(d, path)
            except Exception:  # noqa: BLE001
                return []

        def _safe_econ(d: date):
            try:
                return d, events.econ_on(d, path)
            except Exception as e:  # noqa: BLE001
                gaps.append(f"econ {d}: {e}")
                return d, []

        with ThreadPoolExecutor(max_workers=10) as pool:
            nasdaq_earnings = list(pool.map(_safe_earnings_on, near_weekdays))
            fh_by_sym = dict(pool.map(_safe_fh, all_stock_syms))
            divs_by_sym = dict(pool.map(_safe_div, list(held_map) + list(watch_map)))
            splits_nested = list(pool.map(_safe_splits, near_weekdays[:15]))
            econ_by_day = list(pool.map(_safe_econ, near_weekdays))

        splits_rows = [r for sub_l in splits_nested for r in sub_l]

        # ---------------- LAYER 1A: Earnings (Nasdaq + Finnhub + Implied Move)
        wanted_earn = pool_set | bellwether_only
        merged_earn: List[Dict[str, Any]] = []
        for d, rows in nasdaq_earnings:
            for r in rows:
                sym = r.get("symbol")
                if sym in wanted_earn:
                    merged_earn.append({
                        "symbol": sym,
                        "name": r.get("name") or names.get(sym) or sym,
                        "date": d.isoformat(),
                        "when": r.get("when") or "time not given",
                        "eps_forecast": r.get("eps_forecast"),
                        "revenue_forecast": None,
                        "forecast_currency": "USD",
                        "revenue_currency": "USD",
                        "fiscal_quarter": r.get("fiscal_quarter"),
                        "listed_as": sym,
                    })

        for sym, rows in fh_by_sym.items():
            for r in rows:
                d_str = str(r.get("date") or "")[:10]
                if not d_str:
                    continue
                try:
                    ed = date.fromisoformat(d_str)
                except ValueError:
                    continue
                if not (start <= ed <= end):
                    continue
                existing = next(
                    (m for m in merged_earn if m["symbol"] == sym and abs((date.fromisoformat(m["date"]) - ed).days) <= 6),
                    None,
                )
                if existing:
                    if r.get("revenue_forecast") and not existing.get("revenue_forecast"):
                        existing["revenue_forecast"] = r["revenue_forecast"]
                        existing["revenue_currency"] = r.get("forecast_currency") or "USD"
                    if existing.get("when") == "time not given" and r.get("when") and r.get("when") != "time not given":
                        existing["when"] = r["when"]
                    if not existing.get("fiscal_quarter") and r.get("fiscal_quarter"):
                        existing["fiscal_quarter"] = r["fiscal_quarter"]
                else:
                    merged_earn.append({
                        "symbol": sym,
                        "name": names.get(sym) or sym,
                        "date": d_str,
                        "when": r.get("when") or "time not given",
                        "eps_forecast": r.get("eps_forecast"),
                        "revenue_forecast": r.get("revenue_forecast"),
                        "forecast_currency": r.get("forecast_currency") or "USD",
                        "revenue_currency": r.get("forecast_currency") or "USD",
                        "fiscal_quarter": r.get("fiscal_quarter"),
                        "listed_as": r.get("listed_as") or sym,
                    })

        merged_earn.sort(key=lambda x: x["date"])
        imp_targets = [
            m for m in merged_earn
            if (date.fromisoformat(m["date"]) - start).days <= 45 and prices.get(m["symbol"])
        ][:10]
        if imp_targets:
            with ThreadPoolExecutor(max_workers=4) as pool:
                imp_results = list(pool.map(
                    lambda m: _cached_implied_move(m["symbol"], date.fromisoformat(m["date"]), prices.get(m["symbol"]), path),
                    imp_targets,
                ))
            for m, imp in zip(imp_targets, imp_results):
                m["implied"] = imp

        l1_earn_dates: Dict[str, List[date]] = {}
        for m in merged_earn:
            sym = m["symbol"]
            ed = date.fromisoformat(m["date"])
            l1_earn_dates.setdefault(sym, []).append(ed)
            days_away = (ed - start).days
            bucket = "held" if sym in held_set else ("watchlist" if sym in watch_set else "bellwether")
            rel_all, chains_zh, chains_en = _related_symbols(sym, pool_set)
            rel_held = [s for s in rel_all if s in held_set]
            cur_code = m.get("forecast_currency") or "USD"
            rev_cur = m.get("revenue_currency") or cur_code
            eps_s = _fmt_eps(m.get("eps_forecast"), cur_code)
            rev_s = _fmt_rev(m.get("revenue_forecast"), rev_cur)
            imp_pct = ((m.get("implied") or {}).get("implied_move_pct"))
            bw_group = events.BELLWETHERS.get(sym, (None, None))[1]

            parts_zh = [_when_zh(m.get("when"))]
            parts_en = [_when_en(m.get("when"))]
            if m.get("fiscal_quarter"):
                parts_zh.append(str(m["fiscal_quarter"]))
                parts_en.append(str(m["fiscal_quarter"]))
            if eps_s:
                parts_zh.append(f"预期 EPS {eps_s}" + (f" ({m['listed_as']})" if cur_code != "USD" else ""))
                parts_en.append(f"Est. EPS {eps_s}" + (f" ({m['listed_as']})" if cur_code != "USD" else ""))
            if rev_s:
                parts_zh.append(f"预期营收 {rev_s}")
                parts_en.append(f"Est. Rev {rev_s}")
            if imp_pct:
                parts_zh.append(f"期权隐含 ±{imp_pct}%")
                parts_en.append(f"Implied ±{imp_pct}%")
            if rel_held:
                parts_zh.append(f"传导持仓: {', '.join(rel_held)}")
                parts_en.append(f"Spillover to held: {', '.join(rel_held)}")

            affected = ([sym] if sym in pool_set else []) + ([s for s in rel_all if s != sym] if (bw_group or sym in held_set or sym in {"NVDA", "AVGO", "MU", "AAPL", "AMD", "MSFT", "ASML", "GOOGL", "AMZN", "META", "TSM", "SKHY"}) else [])
            all_events.append({
                "id": f"earn:{sym}:{m['date']}",
                "layer": "L1_calendar",
                "kind": "earnings",
                "bucket": bucket,
                "symbol": sym,
                "name": m["name"],
                "date": m["date"],
                "date_precision": "exact",
                "date_label": "",
                "days_away": days_away,
                "when": m.get("when"),
                "fiscal_quarter": m.get("fiscal_quarter"),
                "eps_forecast": m.get("eps_forecast"),
                "revenue_forecast": m.get("revenue_forecast"),
                "forecast_currency": cur_code,
                "implied_move_pct": imp_pct,
                "bellwether": bw_group,
                "weight_pct": round(held_map[sym]["weight"], 1) if sym in held_map and held_map[sym].get("weight") is not None else None,
                "affected_symbols": affected,
                "related_holdings": rel_held,
                "impact_level": "high" if (bucket == "held" or bw_group or (imp_pct and imp_pct >= 6)) else "medium",
                "title_zh": f"{sym} 财报发布",
                "title_en": f"{sym} Earnings Release",
                "detail_zh": " · ".join(parts_zh),
                "detail_en": " · ".join(parts_en),
                "source_title": "Nasdaq / Finnhub Calendar",
                "source_url": f"https://www.nasdaq.com/market-activity/stocks/{sym.lower()}/earnings",
            })

        # ---------------- LAYER 1B: TSMC Monthly Revenue Schedule (10th of month)
        if "TSM" in pool_set:
            for td in _tsm_monthly_revenue_dates(start, end):
                rel_all, _, _ = _related_symbols("TSM", pool_set)
                rel_held = [s for s in rel_all if s in held_set]
                prev_m = (td.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
                all_events.append({
                    "id": f"corp:TSM:rev:{td.isoformat()}",
                    "layer": "L1_calendar",
                    "kind": "corporate",
                    "bucket": "held" if "TSM" in held_set else "watchlist",
                    "symbol": "TSM",
                    "name": names.get("TSM", "TSMC"),
                    "date": td.isoformat(),
                    "date_precision": "exact",
                    "date_label": "",
                    "days_away": (td - start).days,
                    "weight_pct": round(held_map["TSM"]["weight"], 1) if "TSM" in held_map and held_map["TSM"].get("weight") is not None else None,
                    "affected_symbols": ["TSM"] + [s for s in rel_all if s in {"NVDA", "AMD", "AVGO", "AAPL", "SKHY", "MU", "INTC"}],
                    "related_holdings": rel_held,
                    "impact_level": "high",
                    "title_zh": f"TSM 公布 {prev_m} 月度合并营收",
                    "title_en": f"TSM Monthly Consolidated Revenue ({prev_m})",
                    "detail_zh": "每月10日披露：全球 AI 芯片出货与先进制程稼动率最高频先行验证指标",
                    "detail_en": "10th-of-month release: highest-frequency barometer for AI wafer demand & CoWoS utilization",
                    "source_title": "TSMC Investor Relations",
                    "source_url": "https://investor.tsmc.com/english/monthly-revenue-report",
                })

        # ---------------- LAYER 1B2: Official Semiconductor, Cloud & Investor Conferences
        for conf in OFFICIAL_INDUSTRY_CONFERENCES:
            cd = date.fromisoformat(conf["date"])
            if not (start <= cd <= end):
                continue
            prim = conf["primary"]
            direct_syms = [s for s in conf["direct_symbols"] if s in pool_set]
            aff_syms = [s for s in conf["affected_symbols"] if s in pool_set]
            for s in direct_syms:
                if s not in aff_syms:
                    aff_syms.insert(0, s)
            if not aff_syms and not bellwether_only:
                continue
            rel_held = [s for s in aff_syms if s in held_set]
            bucket = "held" if any(s in held_set for s in direct_syms) else ("watchlist" if direct_syms else "bellwether")
            all_events.append({
                "id": conf["id"],
                "layer": "L1_calendar",
                "kind": conf["kind"],
                "bucket": bucket,
                "symbol": prim if prim in pool_set else (direct_syms[0] if direct_syms else prim),
                "name": names.get(prim, prim),
                "date": conf["date"],
                "date_precision": "exact",
                "date_label": conf.get("date_label") or "",
                "days_away": (cd - start).days,
                "direct_symbols": direct_syms,
                "affected_symbols": aff_syms,
                "related_holdings": rel_held,
                "impact_level": "high",
                "title_zh": conf["title_zh"],
                "title_en": conf["title_en"],
                "detail_zh": conf["detail_zh"],
                "detail_en": conf["detail_en"],
                "source_title": conf["source_title"],
                "source_url": conf["source_url"],
            })

        # ---------------- LAYER 1C: Dividends & Splits
        for sym, rows in divs_by_sym.items():
            if sym not in pool_set:
                continue
            bucket = "held" if sym in held_set else "watchlist"
            qty_held = (held_map.get(sym) or {}).get("quantity") or 0.0
            for r in rows:
                ex_d = date.fromisoformat(r["ex_date"]) if r.get("ex_date") else None
                pay_d = date.fromisoformat(r["pay_date"]) if r.get("pay_date") else None
                amt = r.get("amount") or 0.0
                cur_code = r.get("currency") or "USD"
                payout = round(qty_held * amt, 2) if bucket == "held" and qty_held > 0 and cur_code == "USD" else None
                if ex_d and start <= ex_d <= end:
                    pay_zh = f" · 派息日 {r['pay_date']}" if r.get("pay_date") else ""
                    pay_en = f" · Pay date {r['pay_date']}" if r.get("pay_date") else ""
                    est_zh = f" · 持仓预计分红 ${payout:,.2f}" if payout else ""
                    est_en = f" · Est. payout ${payout:,.2f}" if payout else ""
                    all_events.append({
                        "id": f"div:ex:{sym}:{r['ex_date']}",
                        "layer": "L1_calendar",
                        "kind": "dividend",
                        "bucket": bucket,
                        "symbol": sym,
                        "name": names.get(sym) or sym,
                        "date": r["ex_date"],
                        "date_precision": "exact",
                        "date_label": "",
                        "days_away": (ex_d - start).days,
                        "amount": amt,
                        "currency": cur_code,
                        "pay_date": r.get("pay_date"),
                        "estimated_payout_usd": payout,
                        "weight_pct": round(held_map[sym]["weight"], 1) if sym in held_map and held_map[sym].get("weight") is not None else None,
                        "affected_symbols": [sym],
                        "related_holdings": [sym] if bucket == "held" else [],
                        "impact_level": "medium",
                        "title_zh": f"{sym} 除权除息日 (Ex-Div)",
                        "title_en": f"{sym} Ex-Dividend Date",
                        "detail_zh": f"每股现金派息 ${amt:.4g}{pay_zh}{est_zh}",
                        "detail_en": f"Cash dividend ${amt:.4g}/sh{pay_en}{est_en}",
                        "source_title": "Nasdaq Dividend Calendar",
                        "source_url": f"https://www.nasdaq.com/market-activity/stocks/{sym.lower()}/dividend-history",
                    })
                elif pay_d and start <= pay_d <= end and (not ex_d or ex_d < start):
                    est_zh = f" · 预计到账 ${payout:,.2f}" if payout else ""
                    est_en = f" · Est. payout ${payout:,.2f}" if payout else ""
                    all_events.append({
                        "id": f"div:pay:{sym}:{r['pay_date']}",
                        "layer": "L1_calendar",
                        "kind": "dividend",
                        "bucket": bucket,
                        "symbol": sym,
                        "name": names.get(sym) or sym,
                        "date": r["pay_date"],
                        "date_precision": "exact",
                        "date_label": "",
                        "days_away": (pay_d - start).days,
                        "amount": amt,
                        "currency": cur_code,
                        "pay_date": r["pay_date"],
                        "estimated_payout_usd": payout,
                        "weight_pct": round(held_map[sym]["weight"], 1) if sym in held_map and held_map[sym].get("weight") is not None else None,
                        "affected_symbols": [sym],
                        "related_holdings": [sym] if bucket == "held" else [],
                        "impact_level": "medium",
                        "title_zh": f"{sym} 股息发放日",
                        "title_en": f"{sym} Dividend Payment",
                        "detail_zh": f"每股 ${amt:.4g} (除息日 {r.get('ex_date') or '—'}){est_zh}",
                        "detail_en": f"${amt:.4g}/sh (ex-div {r.get('ex_date') or '—'}){est_en}",
                        "source_title": "Nasdaq Dividend Calendar",
                        "source_url": f"https://www.nasdaq.com/market-activity/stocks/{sym.lower()}/dividend-history",
                    })

        seen_splits: Set[Tuple[str, str]] = set()
        for sp in splits_rows:
            sym = sp["symbol"]
            ex_date_str = sp.get("execution_date") or ""
            if sym not in pool_set or not ex_date_str or (sym, ex_date_str) in seen_splits:
                continue
            try:
                sd = date.fromisoformat(ex_date_str)
            except ValueError:
                continue
            if not (start <= sd <= end):
                continue
            seen_splits.add((sym, ex_date_str))
            bucket = "held" if sym in held_set else "watchlist"
            all_events.append({
                "id": f"split:{sym}:{ex_date_str}",
                "layer": "L1_calendar",
                "kind": "split",
                "bucket": bucket,
                "symbol": sym,
                "name": sp.get("name") or names.get(sym) or sym,
                "date": ex_date_str,
                "date_precision": "exact",
                "date_label": "",
                "days_away": (sd - start).days,
                "ratio": sp.get("ratio"),
                "affected_symbols": [sym],
                "related_holdings": [sym] if bucket == "held" else [],
                "impact_level": "high" if bucket == "held" else "medium",
                "title_zh": f"{sym} 股票拆分 ({sp.get('ratio') or ''})",
                "title_en": f"{sym} Stock Split ({sp.get('ratio') or ''})",
                "detail_zh": f"比例 {sp.get('ratio') or '—'} · 生效日 {ex_date_str}",
                "detail_en": f"Ratio {sp.get('ratio') or '—'} · Effective {ex_date_str}",
                "source_title": "Nasdaq Splits Calendar",
                "source_url": "https://www.nasdaq.com/market-activity/stock-splits",
            })

        # ---------------- LAYER 1D: Official & Generated & Nasdaq Macro Calendar
        seen_econ: Set[Tuple[str, str, str]] = set()
        for m_item in OFFICIAL_MACRO_SCHEDULE + _generated_macro_schedule(start, end):
            md = date.fromisoformat(m_item["date"])
            if start <= md <= end:
                norm = _norm_econ_name(m_item["event"]).lower()
                key_e = (m_item["date"], m_item["country"], norm)
                if key_e in seen_econ:
                    continue
                seen_econ.add(key_e)
                flag = COUNTRY_FLAG.get(m_item["country"], "🌐")
                all_events.append({
                    "id": f"macro:{m_item['date']}:{norm[:24]}",
                    "layer": "L1_calendar",
                    "kind": "macro",
                    "bucket": "macro",
                    "symbol": "MACRO",
                    "name": m_item["country"],
                    "country": m_item["country"],
                    "flag": flag,
                    "date": m_item["date"],
                    "date_precision": "exact",
                    "date_label": "",
                    "days_away": (md - start).days,
                    "gmt": m_item.get("gmt"),
                    "affected_symbols": sorted(pool_set),
                    "related_holdings": sorted(held_set),
                    "impact_level": "high",
                    "title_zh": f"{flag} {m_item['event']}",
                    "title_en": f"{flag} {m_item['event']}",
                    "detail_zh": m_item["note_zh"],
                    "detail_en": m_item["note_en"],
                    "source_title": "Official Fed / BLS / SEC Schedule",
                    "source_url": "",
                })

        for d, rows in econ_by_day:
            d_str = d.isoformat()
            for r in rows:
                country = r.get("country") or ""
                ev_name = (r.get("event") or "").strip()
                if country not in events.ECON_COUNTRIES or not ev_name or not events.ECON_KEYWORDS.search(ev_name):
                    continue
                # Keep timeline crisp: filter out noisy secondary sub-components & minor non-US releases
                if re.search(r"(Continuing Jobless|4-Week Avg|GDP Sales|GDP Price Index|Consumer Credit|Inflation Expectation|Redbook|Bill Auction|Bond Auction|Interest Rate Projection|ISM .* (?:Employment|New Orders|Prices|Business Activity))", ev_name, re.I):
                    continue
                if country != "United States" and not re.search(r"\b(Rate Decision|Interest Rate|ECB|BoE|BoJ|GDP|Exports|CPI)\b", ev_name, re.I):
                    continue
                norm = _norm_econ_name(ev_name).lower()
                if "pce" in norm:
                    norm = "core pce"
                elif norm.startswith("gdp"):
                    norm = "gdp"
                # Avoid duplicating official US CPI / Nonfarm / FOMC rows on the exact same date
                if country == "United States" and any(
                    k[0] == d_str and (
                        ("cpi" in norm and "cpi" in k[2])
                        or (("nonfarm" in norm or "payroll" in norm) and "nonfarm" in k[2])
                        or (("fomc" in norm or "rate decision" in norm) and "fomc" in k[2])
                    )
                    for k in seen_econ
                ):
                    continue
                if (d_str, country, norm) in seen_econ:
                    continue
                seen_econ.add((d_str, country, norm))
                flag = COUNTRY_FLAG.get(country, "🌐")
                major_macro = bool(re.search(r"\b(CPI|PCE|Nonfarm|Payrolls?|FOMC|Rate Decision|GDP|ISM)\b", ev_name, re.I))
                parts_zh, parts_en = [], []
                if r.get("gmt"):
                    parts_zh.append(f"{r['gmt']} GMT")
                    parts_en.append(f"{r['gmt']} GMT")
                if r.get("consensus"):
                    parts_zh.append(f"预期 {r['consensus']}")
                    parts_en.append(f"Consensus {r['consensus']}")
                if r.get("previous"):
                    parts_zh.append(f"前值 {r['previous']}")
                    parts_en.append(f"Prev {r['previous']}")
                aff_syms = sorted(pool_set) if (country == "United States" and major_macro) else (
                    [s for s in ("TSM", "SKHY", "NVDA", "AMD", "AVGO", "MU", "INTC", "ASML") if s in pool_set]
                    if country in ("South Korea", "Taiwan")
                    else [s for s in ("QQQ", "SPY") if s in pool_set]
                )
                all_events.append({
                    "id": f"econ:{d_str}:{country}:{norm[:24]}",
                    "layer": "L1_calendar",
                    "kind": "macro",
                    "bucket": "macro",
                    "symbol": "MACRO",
                    "name": country,
                    "country": country,
                    "flag": flag,
                    "date": d_str,
                    "date_precision": "exact",
                    "date_label": "",
                    "days_away": (d - start).days,
                    "gmt": r.get("gmt"),
                    "consensus": r.get("consensus"),
                    "previous": r.get("previous"),
                    "affected_symbols": aff_syms,
                    "related_holdings": [s for s in aff_syms if s in held_set],
                    "impact_level": "high" if (major_macro and country == "United States") else "medium",
                    "title_zh": f"{flag} {country} · {ev_name}",
                    "title_en": f"{flag} {country} · {ev_name}",
                    "detail_zh": " · ".join(parts_zh) or country,
                    "detail_en": " · ".join(parts_en) or country,
                    "source_title": "Nasdaq Economic Calendar",
                    "source_url": "https://www.nasdaq.com/market-activity/economic-calendar",
                })

        # ---------------- LAYERS 2 & 3: Pre-collected Extracted & Web-Swept Catalysts
        for row in _stored_catalysts(start, end, path=path):
            sym = row["symbol"]
            if sym != "MACRO" and sym not in pool_set and sym not in events.BELLWETHERS:
                continue
            if _is_routine_sec_row(row):
                continue
            if CLICKBAIT_TITLE_RE.search(row.get("title_en") or "") or _url_domain(row.get("source_url") or "") in LOW_QUALITY_DOMAINS:
                continue
            ed = date.fromisoformat(row["event_date"])
            # Skip L2/L3 earnings chatter within +/- 5 days of an authoritative L1 earnings date
            combo_title = f"{row['title_en']} {row['title_zh']}"
            if any(abs((ed - ld).days) <= 5 for ld in l1_earn_dates.get(sym, [])) and EARNINGS_NOISE_RE.search(combo_title):
                continue
            bucket = "macro" if sym == "MACRO" else ("held" if sym in held_set else ("watchlist" if sym in watch_set else "bellwether"))
            aff = [s for s in (row.get("affected_symbols") or []) if s in pool_set]
            if sym in pool_set and sym not in aff:
                aff = [sym] + aff
            if sym == "MACRO" and not aff:
                aff = sorted(pool_set)
            if not aff and sym in events.BELLWETHERS:
                rel_all, _, _ = _related_symbols(sym, pool_set)
                aff = rel_all
            rel_held = [s for s in aff if s in held_set]
            all_events.append({
                "id": f"col:{row['id']}",
                "layer": row["layer"],
                "kind": row["kind"],
                "bucket": bucket,
                "symbol": sym,
                "name": names.get(sym) or sym,
                "date": row["event_date"],
                "date_precision": row.get("date_precision") or "exact",
                "date_label": row.get("date_label") or "",
                "days_away": (ed - start).days,
                "weight_pct": round(held_map[sym]["weight"], 1) if sym in held_map and held_map[sym].get("weight") is not None else None,
                "affected_symbols": aff,
                "related_holdings": rel_held,
                "impact_level": row.get("impact_level") or "medium",
                "title_zh": row["title_zh"],
                "title_en": row["title_en"],
                "detail_zh": row["detail_zh"],
                "detail_en": row["detail_en"],
                "source_title": row.get("source_title") or "",
                "source_url": row.get("source_url") or "",
            })

        # Deduplicate across all layers (L1 / L3 / L2) and fold redundant sources
        all_events = _dedupe_events(all_events, pool_set=pool_set, held_set=held_set)

        # Filter user-dismissed catalysts
        dismissed_ids, dismissed_sigs = _load_dismissed(path)
        dismissed_count = len(dismissed_ids)
        if dismissed_ids or dismissed_sigs:
            all_events = [
                ev for ev in all_events
                if ev.get("id") not in dismissed_ids and ev.get("event_sig") not in dismissed_sigs
            ]

        bucket_rank = {"held": 0, "watchlist": 1, "macro": 2, "bellwether": 3}
        layer_rank = {"L1_calendar": 0, "L3_web": 1, "L2_extracted": 2}
        all_events.sort(key=lambda x: (x["date"], bucket_rank.get(x["bucket"], 9), layer_rank.get(x["layer"], 9), x.get("symbol") or ""))

        # ---------------- Build Per-Stock Catalyst Map for EVERY Holding & Watchlist Stock
        per_stock: Dict[str, Dict[str, Any]] = {}
        for m in symbols_meta:
            sym = m["symbol"]
            aliases = _company_aliases(sym, m.get("name") or "")
            direct: List[Dict[str, Any]] = []
            spillover: List[Dict[str, Any]] = []
            macro_list: List[Dict[str, Any]] = []
            for ev in all_events:
                title_combo = f"{ev.get('title_en') or ''} {ev.get('title_zh') or ''}"
                named_in_title = sym in (ev.get("affected_symbols") or []) and any(_text_mentions_alias(title_combo, a) for a in aliases)
                if ev["symbol"] == sym or sym in (ev.get("direct_symbols") or []) or (ev["layer"] != "L1_calendar" and named_in_title):
                    direct.append(ev)
                elif ev["bucket"] == "macro" and (ev["impact_level"] == "high" or ev["kind"] == "policy") and sym in (ev.get("affected_symbols") or []):
                    macro_list.append(ev)
                elif sym in (ev.get("affected_symbols") or []):
                    spillover.append(ev)
            per_stock[sym] = {
                **m,
                "direct_count": len(direct),
                "spillover_count": len(spillover),
                "macro_count": len(macro_list),
                "total_count": len(direct) + len(spillover) + len(macro_list),
                "next_direct": direct[0] if direct else None,
                "direct": direct,
                "spillover": spillover[:20],
                "macro": macro_list[:16],
            }

        with _feed_cache_lock:
            if len(_feed_cache) >= 16:
                _feed_cache.clear()
            _feed_cache[cache_key] = (
                time.time(),
                {
                    "all_events": all_events,
                    "per_stock": per_stock,
                    "gaps": gaps,
                    "dismissed_count": dismissed_count,
                    "calendar_coverage_days": calendar_coverage_days,
                },
            )

    # Filter timeline to requested `scope` / `symbols`
    def _matches_scope(ev: Dict[str, Any]) -> bool:
        if explicit_filter:
            return ev["symbol"] in explicit_filter or bool(set(ev.get("affected_symbols") or []) & explicit_filter)
        if scope == "holdings":
            return ev["bucket"] == "held" or bool(ev.get("related_holdings")) or (ev["bucket"] == "macro" and ev["impact_level"] == "high")
        if scope == "watchlist":
            return ev["bucket"] == "watchlist" or any(s in watch_set for s in (ev.get("affected_symbols") or []))
        return True

    timeline = [ev for ev in all_events if _matches_scope(ev)]

    held_direct = [e for e in timeline if e["bucket"] == "held"]
    watch_direct = [e for e in timeline if e["bucket"] == "watchlist"]

    return {
        "from": start.isoformat(),
        "to": end.isoformat(),
        "days": days,
        "scope": scope,
        "symbols_meta": symbols_meta,
        "per_stock": per_stock,
        "collection": collection_status(path),
        "summary": {
            "total": len(timeline),
            "l1": sum(1 for e in timeline if e["layer"] == "L1_calendar"),
            "l2": sum(1 for e in timeline if e["layer"] == "L2_extracted"),
            "l3": sum(1 for e in timeline if e["layer"] == "L3_web"),
            "earnings": sum(1 for e in timeline if e["kind"] == "earnings"),
            "macro": sum(1 for e in timeline if e["kind"] == "macro"),
            "dividends": sum(1 for e in timeline if e["kind"] in ("dividend", "split")),
            "catalysts": sum(1 for e in timeline if e["kind"] in ("product", "policy", "legal", "corporate", "analyst")),
            "held_events": len(held_direct),
            "watch_events": len(watch_direct),
            "next_held": held_direct[0] if held_direct else None,
            "next_watch": watch_direct[0] if watch_direct else None,
            "dismissed_count": dismissed_count,
            "calendar_coverage_days": calendar_coverage_days,
        },
        "timeline": timeline,
        "data_gaps": gaps,
    }
