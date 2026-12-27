"""
Institutional A+H Core Universe & Exchange Microstructure Definitions.

Covers 22 high-liquidity, survivorship-bias-free flagship ETFs and mega-cap
index leaders across Shanghai (SH), Shenzhen (SZ), and Hong Kong (HKEx),
plus 7 disjoint HKEx 0%-Stamp-Duty T+0 Bi-Directional Macro-Tech ETFs.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional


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

# Disjoint HKEx 0%-Stamp-Duty T+0 Bi-Directional High-Frequency ETF Universe (Engine B: AH-HF-BiDir-T0-Alpha v2.2)
# Kept separate from `UNIVERSE` so Engine A (22 core swing assets) remains 100% untouched & zero-collision.
HF_T0_UNIVERSE: List[AssetSpec] = [
    AssetSpec("hk07226", "7226.HK", "南方两倍看多恒科", "HK", "HKD", "ETF", "HK_TECH", 100, False, None),
    AssetSpec("hk07552", "7552.HK", "南方两倍看空恒科", "HK", "HKD", "ETF", "HK_TECH_BEAR", 100, False, None),
    AssetSpec("hk07200", "7200.HK", "南方两倍看多恒指", "HK", "HKD", "ETF", "HK_BROAD", 100, False, None),
    AssetSpec("hk07500", "7500.HK", "南方两倍看空恒指", "HK", "HKD", "ETF", "HK_BROAD_BEAR", 100, False, None),
    AssetSpec("hk07266", "7266.HK", "南方两倍做多纳指", "HK", "HKD", "ETF", "US_NDX", 100, False, None),
    AssetSpec("hk07568", "7568.HK", "南方两倍看空纳指", "HK", "HKD", "ETF", "US_NDX_BEAR", 100, False, None),
    AssetSpec("hk07299", "7299.HK", "南方两倍看多黄金", "HK", "HKD", "ETF", "GOLD", 100, False, None),
]
HF_ASSET_BY_SYMBOL: Dict[str, AssetSpec] = {a.symbol: a for a in HF_T0_UNIVERSE}
EXTENDED_ASSET_BY_SYMBOL: Dict[str, AssetSpec] = {**ASSET_BY_SYMBOL, **HF_ASSET_BY_SYMBOL}

# Empirically calibrated HKEx L1 spread + market-impact slippage tiers (bps) from 2024-2026 5m turnover:
# - Tier-1 Mega-Liquidity (270M ~ 1,024M HKD/day): 7226.HK, 7552.HK, 7200.HK, 7500.HK -> 3.5 ~ 4.0 bps
# - Tier-2 Moderate/Thin-Liquidity (3.6M ~ 21.2M HKD/day): 7299.HK, 7568.HK, 7266.HK -> 7.0 ~ 8.0 bps
HF_LIVE_SLIP_BPS: Dict[str, float] = {
    "7226.HK": 3.5,
    "7552.HK": 3.5,
    "7200.HK": 4.0,
    "7500.HK": 4.0,
    "7299.HK": 7.0,
    "7568.HK": 7.0,
    "7266.HK": 8.0,
}
HK_LIVE_PLATFORM_FEE_HKD: float = 15.0


@dataclass(frozen=True)
class FeeBreakdown:
    commission: float          # Brokerage commission in asset native currency
    stamp_duty: float          # Government stamp duty in asset native currency
    exchange_levy: float       # Transfer fee (CN) or CCASS/SFC/AFRC/HKEx statutory fees (HK)
    slippage_cost: float       # Estimated market impact / spread cost
    total_fee: float           # commission + platform_fee + stamp_duty + exchange_levy (cash fee deducted)
    effective_price: float     # Fill price after slippage
    platform_fee: float = 0.0  # Fixed per-order live broker platform usage fee (e.g. LongPort HK$15.00/order)


def compute_hk_live_fee_hkd(
    asset_type: str,
    side: str,
    notional_hkd: float,
    hk_platform_fee: float = HK_LIVE_PLATFORM_FEE_HKD,
) -> FeeBreakdown:
    """
    Compute exact Hong Kong (HKEx / LongPort Live) explicit brokerage & statutory fees on a given HKD notional
    without double-counting slippage:
    - Platform fee: fixed HK$15.00 per order (configurable via `hk_platform_fee`)
    - HK ETF: 2.0 bps commission (min HK$3.00), HK$0 stamp duty, 0.85 bps HKEx/SFC/AFRC levies +
              0.20 bps HKSCC CCASS settlement fee (min HK$2.00, max HK$100.00)
    - HK STOCK: 3.0 bps commission (min HK$3.00) + HK$15.00 platform fee, 10 bps BOTH-SIDE stamp duty
                rounded UP to nearest HK$1.00, 0.85 bps HKEx/SFC/AFRC levies + CCASS settlement fee
    """
    notional = max(0.0, float(notional_hkd))
    if notional <= 0.0:
        return FeeBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    atype_u = str(asset_type).upper()
    plat_fee = max(0.0, float(hk_platform_fee))
    ccass_fee = min(100.0, max(2.00, notional * 0.00002))
    statutory_levy = notional * 0.000085
    exchange_levy = ccass_fee + statutory_levy

    if atype_u == "ETF":
        commission = max(3.00, notional * 0.0002)
        stamp_duty = 0.0
    else:
        commission = max(3.00, notional * 0.0003)
        stamp_duty = math_ceil_hkd(notional * 0.0010)

    total_fee = round(commission + plat_fee + stamp_duty + exchange_levy, 2)
    return FeeBreakdown(
        commission=round(commission, 2),
        stamp_duty=round(stamp_duty, 2),
        exchange_levy=round(exchange_levy, 2),
        slippage_cost=0.0,
        total_fee=total_fee,
        effective_price=0.0,
        platform_fee=round(plat_fee, 2),
    )


def is_economical_hk_order(
    notional_hkd: float,
    total_fee_hkd: float,
    min_notional_hkd: float = 5000.0,
    max_fee_ratio: float = 0.0050,
) -> bool:
    """
    Guard against small-lot fragmentation on HKEx where a fixed HK$15 platform fee + minimum commission/CCASS
    (~HK$20 floor) creates punitive effective fee drag (>50 bps one-way / >100 bps round-trip).
    """
    notional = float(notional_hkd)
    if notional < max(0.0, float(min_notional_hkd)) - 1e-6:
        return False
    if notional <= 0.0:
        return False
    return (float(total_fee_hkd) / notional) <= max(0.0001, float(max_fee_ratio)) + 1e-9


def compute_execution_fees(
    spec: AssetSpec,
    side: str,
    raw_price: float,
    quantity: int,
    hk_platform_fee_hkd: Optional[float] = None,
    slippage_bps_override: Optional[float] = None,
    hk_platform_fee: Optional[float] = None,
) -> FeeBreakdown:
    """
    Exact institutional transaction cost calculator for A-shares and Hong Kong stocks.
    - CN ETF: 1.5 bps commission (min 0.2 CNY), 0 platform fee, 0 stamp duty, 4 bps slippage
    - CN STOCK: 1.5 bps commission (min 5.0 CNY), 0 platform fee, 5 bps SELL stamp duty (halved Aug 2023),
                0.1 bps CSI transfer fee, 6 bps slippage
    - HK ETF: 2.0 bps commission (min 3.0 HKD), HK$15.0 platform fee, 0 stamp duty (HK ETF stamp-duty waiver),
              0.85 bps HKEx/SFC/AFRC levies + 0.2 bps CCASS fee (min 2.0 HKD), 5 bps slippage (or symbol-tiered)
    - HK STOCK: 3.0 bps commission (min 3.0 HKD), HK$15.0 platform fee, 10 bps BOTH-SIDE stamp duty (0.10%,
                rounded up to HK$1), 0.85 bps HKEx/SFC/AFRC levies + CCASS fee (min 2.0 HKD), 6 bps slippage
    """
    if quantity <= 0 or raw_price <= 0:
        return FeeBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, max(0.0, float(raw_price)), 0.0)

    eff_hk_plat = (
        float(hk_platform_fee_hkd)
        if hk_platform_fee_hkd is not None
        else (float(hk_platform_fee) if hk_platform_fee is not None else HK_LIVE_PLATFORM_FEE_HKD)
    )

    side_u = side.upper()
    if slippage_bps_override is not None:
        slip_bps = max(0.0, float(slippage_bps_override)) * 1e-4
    elif spec.market == "CN":
        slip_bps = 0.0004 if spec.asset_type == "ETF" else 0.0006
    else:
        slip_bps = 0.0005 if spec.asset_type == "ETF" else 0.0006

    eff_price = raw_price * (1.0 + slip_bps) if side_u == "BUY" else raw_price * (1.0 - slip_bps)
    eff_price = round(eff_price, 4 if spec.asset_type == "ETF" else 3)
    notional = eff_price * quantity
    slippage_cost = abs(eff_price - raw_price) * quantity

    if spec.market == "CN":
        platform_fee = 0.0
        if spec.asset_type == "ETF":
            commission = max(0.20, notional * 0.00015)
            stamp_duty = 0.0
            exchange_levy = 0.0
        else:
            commission = max(5.00, notional * 0.00015)
            stamp_duty = notional * 0.0005 if side_u == "SELL" else 0.0
            exchange_levy = notional * 0.00001
        total_fee = round(commission + platform_fee + stamp_duty + exchange_levy, 2)
    else:  # HK
        hk_fee = compute_hk_live_fee_hkd(spec.asset_type, side_u, notional, hk_platform_fee=eff_hk_plat)
        commission = hk_fee.commission
        platform_fee = hk_fee.platform_fee
        stamp_duty = hk_fee.stamp_duty
        exchange_levy = hk_fee.exchange_levy
        total_fee = hk_fee.total_fee

    return FeeBreakdown(
        commission=round(commission, 2),
        stamp_duty=round(stamp_duty, 2),
        exchange_levy=round(exchange_levy, 2),
        slippage_cost=round(slippage_cost, 2),
        total_fee=total_fee,
        effective_price=eff_price,
        platform_fee=round(platform_fee, 2),
    )


def math_ceil_hkd(val: float) -> float:
    """Inland Revenue Ordinance (HK): stamp duty is rounded up to the nearest HK$1.00."""
    import math
    return float(max(1, math.ceil(val - 1e-9))) if val > 0 else 0.0


# HKEx Second Schedule Spread Tables:
# Part A: Equities (Stocks)
_HK_STOCK_SPREAD_BANDS = (
    (0.25, "0.001"),
    (0.50, "0.005"),
    (10.00, "0.01"),
    (20.00, "0.02"),
    (100.00, "0.05"),
    (200.00, "0.10"),
    (500.00, "0.20"),
    (1000.00, "0.50"),
    (2000.00, "1.00"),
    (5000.00, "2.00"),
    (9995.00, "5.00"),
)

# Part B: Exchange Traded Products (ETFs / Money-Market ETFs)
_HK_ETF_SPREAD_BANDS = (
    (2.00, "0.001"),
    (5.00, "0.002"),
    (10.00, "0.005"),
    (20.00, "0.01"),
    (100.00, "0.02"),
    (9995.00, "0.05"),
)


def get_exchange_tick_size(price: float, market: str, asset_type: str = "STOCK") -> float:
    """
    Return exact exchange minimum price fluctuation (tick size) for SSE/SZSE and HKEx.
    - CN STOCK: ¥0.01
    - CN ETF:   ¥0.001
    - HK STOCK: HKEx Part A Spread Table (0.001 .. 5.00)
    - HK ETF:   HKEx Part B Spread Table (0.001 .. 0.05)
    """
    px = max(float(price), 0.01)
    mkt = market.upper()
    atype = asset_type.upper()
    if mkt == "CN":
        return 0.001 if atype == "ETF" else 0.01
    bands = _HK_ETF_SPREAD_BANDS if atype == "ETF" else _HK_STOCK_SPREAD_BANDS
    for upper, step_s in bands:
        if px <= upper + 1e-9:
            return float(step_s)
    return float(bands[-1][1])


def quantize_tick_price(
    price: float,
    market: str,
    asset_type: str = "STOCK",
    mode: str = "nearest",
) -> float:
    """
    Quantize raw order price to an exact valid exchange tick multiple using Decimal math.
    `mode`:
      - `"nearest"`: round half-up to nearest valid tick
      - `"ceil"` / `"buy"`: round UP to next valid tick (aggressive BUY / price floor)
      - `"floor"` / `"sell"`: round DOWN to previous valid tick (aggressive SELL / price cap)
    """
    from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP

    px = max(float(price), 0.001)
    tick_f = get_exchange_tick_size(px, market, asset_type)
    d_px = Decimal(f"{px:.6f}")
    d_tick = Decimal(str(tick_f))

    m = mode.lower()
    if m in ("ceil", "up", "buy"):
        rounding = ROUND_CEILING
    elif m in ("floor", "down", "sell"):
        rounding = ROUND_FLOOR
    else:
        rounding = ROUND_HALF_UP

    steps = (d_px / d_tick).to_integral_value(rounding=rounding)
    quantized = max(d_tick, steps * d_tick)
    # Re-verify band boundary crossing (e.g. ceiling across 20.00 -> 20.05 on HK Stock)
    tick_check = Decimal(str(get_exchange_tick_size(float(quantized), market, asset_type)))
    if tick_check != d_tick:
        steps2 = (quantized / tick_check).to_integral_value(rounding=rounding)
        quantized = max(tick_check, steps2 * tick_check)
    return float(quantized)
