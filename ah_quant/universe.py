"""
Institutional A+H Core Universe & Exchange Microstructure Definitions.

Covers 22 high-liquidity, survivorship-bias-free flagship ETFs and mega-cap
index leaders across Shanghai (SH), Shenzhen (SZ), and Hong Kong (HKEx).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass(frozen=True)
class AssetSpec:
    code: str          # Tencent quote code, e.g. "sh510300", "hk00700"
    symbol: str        # Canonical symbol, e.g. "510300.SH", "00700.HK"
    name: str
    market: str        # "CN" (A-share) or "HK" (Hong Kong)
    currency: str      # "CNY" or "HKD"
    asset_type: str    # "ETF" or "STOCK"
    category: str      # "BROAD", "TECH", "DIVIDEND", "BROKER", "GOLD", "BOND", "BLUECHIP"
    lot_size: int      # Minimum exchange board lot
    t_plus_one: bool   # True for CN stocks/bond/equity ETFs in standard A-share rules; False for HK (T+0)
    price_limit_pct: float | None  # 0.10 or 0.20 for CN, None for HK

    def to_dict(self) -> dict:
        return asdict(self)


UNIVERSE: List[AssetSpec] = [
    # ==================== A-Share Core ETFs (CNY, 0 Stamp Duty) ====================
    AssetSpec("sh510300", "510300.SH", "沪深300ETF", "CN", "CNY", "ETF", "BROAD", 100, True, 0.10),
    AssetSpec("sh510500", "510500.SH", "中证500ETF", "CN", "CNY", "ETF", "BROAD", 100, True, 0.10),
    AssetSpec("sz159915", "159915.SZ", "创业板ETF", "CN", "CNY", "ETF", "TECH", 100, True, 0.20),
    AssetSpec("sh588000", "588000.SH", "科创50ETF", "CN", "CNY", "ETF", "TECH", 100, True, 0.20),
    AssetSpec("sh512480", "512480.SH", "半导体ETF", "CN", "CNY", "ETF", "TECH", 100, True, 0.10),
    AssetSpec("sh512880", "512880.SH", "证券ETF", "CN", "CNY", "ETF", "BROKER", 100, True, 0.10),
    AssetSpec("sh512890", "512890.SH", "红利低波ETF", "CN", "CNY", "ETF", "DIVIDEND", 100, True, 0.10),
    AssetSpec("sh518880", "518880.SH", "黄金ETF", "CN", "CNY", "ETF", "GOLD", 100, False, 0.10),
    AssetSpec("sh511010", "511010.SH", "国债ETF", "CN", "CNY", "ETF", "BOND", 100, False, 0.10),
    # ==================== A-Share Flagship Mega-Caps (CNY, T+1) ====================
    AssetSpec("sh600519", "600519.SH", "贵州茅台", "CN", "CNY", "STOCK", "BLUECHIP", 100, True, 0.10),
    AssetSpec("sz300750", "300750.SZ", "宁德时代", "CN", "CNY", "STOCK", "TECH", 100, True, 0.20),
    AssetSpec("sh600036", "600036.SH", "招商银行", "CN", "CNY", "STOCK", "DIVIDEND", 100, True, 0.10),
    AssetSpec("sh601899", "601899.SH", "紫金矿业", "CN", "CNY", "STOCK", "GOLD", 100, True, 0.10),
    AssetSpec("sh600900", "600900.SH", "长江电力", "CN", "CNY", "STOCK", "DIVIDEND", 100, True, 0.10),
    # ==================== Hong Kong Flagship ETFs & Leaders (HKD, T+0) ====================
    AssetSpec("hk02800", "02800.HK", "盈富基金", "HK", "HKD", "ETF", "BROAD", 500, False, None),
    AssetSpec("hk03033", "03033.HK", "南方恒生科技", "HK", "HKD", "ETF", "TECH", 200, False, None),
    AssetSpec("hk00700", "00700.HK", "腾讯控股", "HK", "HKD", "STOCK", "TECH", 100, False, None),
    AssetSpec("hk01810", "01810.HK", "小米集团-W", "HK", "HKD", "STOCK", "TECH", 200, False, None),
    AssetSpec("hk03690", "03690.HK", "美团-W", "HK", "HKD", "STOCK", "TECH", 100, False, None),
    AssetSpec("hk00883", "00883.HK", "中国海洋石油", "HK", "HKD", "STOCK", "DIVIDEND", 1000, False, None),
    AssetSpec("hk00941", "00941.HK", "中国移动", "HK", "HKD", "STOCK", "DIVIDEND", 500, False, None),
    AssetSpec("hk00388", "00388.HK", "香港交易所", "HK", "HKD", "STOCK", "BROKER", 100, False, None),
]

ASSET_BY_SYMBOL: Dict[str, AssetSpec] = {a.symbol: a for a in UNIVERSE}
ASSET_BY_CODE: Dict[str, AssetSpec] = {a.code: a for a in UNIVERSE}
DEFENSIVE_BOND_SYMBOL = "511010.SH"


@dataclass(frozen=True)
class FeeBreakdown:
    commission: float      # In asset native currency
    stamp_duty: float      # In asset native currency
    exchange_levy: float   # Transfer fee (CN) or SFC/FRC/HKEx levy (HK)
    slippage_cost: float   # Estimated market impact / spread cost
    total_fee: float       # commission + stamp_duty + exchange_levy (cash fee deducted)
    effective_price: float # Fill price after slippage


def compute_execution_fees(spec: AssetSpec, side: str, raw_price: float, quantity: int) -> FeeBreakdown:
    """
    Exact institutional transaction cost calculator for A-shares and Hong Kong stocks.
    - CN ETF: 1.5 bps commission (min 0.2 CNY), 0 stamp duty, 4 bps slippage
    - CN STOCK: 1.5 bps commission (min 5.0 CNY), 5 bps SELL stamp duty (halved Aug 2023),
                0.1 bps CSI transfer fee, 6 bps slippage
    - HK ETF: 2.0 bps commission (min 3.0 HKD), 0 stamp duty (HK ETF stamp-duty waiver),
              0.85 bps HKEx/SFC fees, 5 bps slippage
    - HK STOCK: 3.0 bps commission (min 15.0 HKD), 10 bps BOTH-SIDE stamp duty (0.10%),
                0.85 bps HKEx/SFC/AFRC levies, 6 bps slippage
    """
    side_u = side.upper()
    if spec.market == "CN":
        slip_bps = 0.0004 if spec.asset_type == "ETF" else 0.0006
    else:
        slip_bps = 0.0005 if spec.asset_type == "ETF" else 0.0006

    eff_price = raw_price * (1.0 + slip_bps) if side_u == "BUY" else raw_price * (1.0 - slip_bps)
    eff_price = round(eff_price, 4 if spec.asset_type == "ETF" else 3)
    notional = eff_price * quantity
    slippage_cost = abs(eff_price - raw_price) * quantity

    if spec.market == "CN":
        if spec.asset_type == "ETF":
            commission = max(0.20, notional * 0.00015)
            stamp_duty = 0.0
            exchange_levy = 0.0
        else:
            commission = max(5.00, notional * 0.00015)
            stamp_duty = notional * 0.0005 if side_u == "SELL" else 0.0
            exchange_levy = notional * 0.00001
    else:  # HK
        if spec.asset_type == "ETF":
            commission = max(3.00, notional * 0.0002)
            stamp_duty = 0.0
            exchange_levy = notional * 0.000085
        else:
            commission = max(15.00, notional * 0.0003)
            stamp_duty = math_ceil_hkd(notional * 0.0010)  # HK stamp duty rounded up to nearest HK$1!
            exchange_levy = notional * 0.000085

    total_fee = round(commission + stamp_duty + exchange_levy, 2)
    return FeeBreakdown(
        commission=round(commission, 2),
        stamp_duty=round(stamp_duty, 2),
        exchange_levy=round(exchange_levy, 2),
        slippage_cost=round(slippage_cost, 2),
        total_fee=total_fee,
        effective_price=eff_price,
    )


def math_ceil_hkd(val: float) -> float:
    """Inland Revenue Ordinance (HK): stamp duty is rounded up to the nearest HK$1.00."""
    import math
    return float(max(1, math.ceil(val - 1e-9))) if val > 0 else 0.0
