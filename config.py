"""Project-wide configuration: tickers, paths, defaults."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

# .NS suffix = NSE listing on Yahoo Finance
ETF_UNIVERSE = [
    "NIFTYBEES.NS",   # Nifty 50
    "BANKBEES.NS",    # Bank Nifty
    "GOLDBEES.NS",    # Gold
    "JUNIORBEES.NS",  # Nifty Next 50
    "LIQUIDBEES.NS",  # Liquid (cash-equivalent)
]

DEFAULT_START = "2015-01-01"

INITIAL_CAPITAL_INR = 10_000.0

# ---- Stock universe ----
# Large-cap Indian stocks roughly corresponding to the Nifty 100. Hand-picked
# to skew toward names listed before 2015 so most have full history.
#
# IMPORTANT: this is TODAY's universe. Stocks that fell out of the Nifty 100
# over the past decade (mostly losers) are not represented. This is classic
# survivorship bias and inflates backtest returns relative to a properly-
# reconstituted historical universe. Results from this list should be treated
# as an UPPER BOUND on true past performance.
NIFTY_100_UNIVERSE = [
    # Banking & financial services
    "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS",
    "BAJFINANCE.NS", "BAJAJFINSV.NS", "INDUSINDBK.NS", "PNB.NS", "BANKBARODA.NS",
    "CHOLAFIN.NS", "LICHSGFIN.NS", "MUTHOOTFIN.NS", "PFC.NS", "RECLTD.NS",
    "ICICIGI.NS", "SBILIFE.NS",
    # IT services
    "TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS",
    # Energy / oil & gas / utilities
    "RELIANCE.NS", "ONGC.NS", "IOC.NS", "BPCL.NS", "GAIL.NS",
    "NTPC.NS", "POWERGRID.NS", "COALINDIA.NS", "TATAPOWER.NS",
    # Auto
    "MARUTI.NS", "TATAMOTORS.NS", "M&M.NS", "HEROMOTOCO.NS", "BAJAJ-AUTO.NS",
    "EICHERMOT.NS", "TVSMOTOR.NS", "MRF.NS", "BOSCHLTD.NS", "MOTHERSON.NS",
    # Pharma & healthcare
    "SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS", "LUPIN.NS",
    "BIOCON.NS", "TORNTPHARM.NS", "ALKEM.NS", "ABBOTINDIA.NS",
    # FMCG / consumer
    "HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS", "TATACONSUM.NS",
    "DABUR.NS", "GODREJCP.NS", "MARICO.NS", "COLPAL.NS", "UBL.NS",
    # Materials / metals / cement
    "ULTRACEMCO.NS", "GRASIM.NS", "SHREECEM.NS", "AMBUJACEM.NS",
    "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "VEDL.NS", "NMDC.NS",
    "SAIL.NS", "JINDALSTEL.NS",
    # Capital goods / infra / others
    "LT.NS", "ASIANPAINT.NS", "BHARTIARTL.NS", "TITAN.NS",
    "PIDILITIND.NS", "BERGEPAINT.NS", "HAVELLS.NS", "VOLTAS.NS", "BATAINDIA.NS",
    "TRENT.NS", "JUBLFOOD.NS", "ADANIENT.NS", "ADANIPORTS.NS", "DLF.NS",
    "SIEMENS.NS", "NAUKRI.NS", "PEL.NS", "SRF.NS", "INDIGO.NS",
    "BAJAJHLDNG.NS", "PIIND.NS",
]

# ---- Survivorship-bias mitigation ----
# Names that were prominent in the Nifty 100 over the past decade but aren't in
# today's index. Many are collapsed/declined stocks — exactly the kind that
# survivorship bias hides. Adding them makes the universe more representative
# of the *actual* opportunity set a 2015 trader would have faced.
#
# This is a partial fix (Tier 1). A proper fix needs historical Nifty 100
# constituents reconstituted month-by-month from NSE archives.
NIFTY_100_HISTORICAL_ADDITIONS = [
    # Banks/financials that crashed or got marginalized
    "YESBANK.NS",       # was in Nifty 50, ran up then collapsed in 2020
    "IDFCFIRSTB.NS",
    "IDBI.NS",
    "IDEA.NS",          # Vodafone Idea — was in Nifty 50
    "RBLBANK.NS",
    "FEDERALBNK.NS",
    "BANKINDIA.NS",
    "UNIONBANK.NS",
    "CANBK.NS",
    # Industrial / commodity names that lost prominence
    "SUZLON.NS",        # major 2007-2008 mover, collapsed
    "BHEL.NS",          # was in Nifty 50 historically
    "JSPL.NS",          # Jindal Steel & Power
    "GMRINFRA.NS",      # already in main list but keep
    # Media / telecom names that declined
    "ZEEL.NS",          # already in main list but keep
    "DISHTV.NS",
    "TATACOMM.NS",
    # Pharma names that fell out
    "GLENMARK.NS",
    "WOCKPHARMA.NS",
    "AUROPHARMA.NS",
    # Real estate
    "GODREJPROP.NS",
    "OBEROIRLTY.NS",
    # Misc Nifty 100 ex-members
    "MFSL.NS",          # Max Financial
    "MANAPPURAM.NS",
    "ENGINERSIN.NS",    # Engineers India
    "IRCTC.NS",         # listed 2019
    "DMART.NS",         # listed 2017 (AvenueSupermarts)
]

# Combined universe with duplicates removed
NIFTY_100_EXTENDED_UNIVERSE = sorted(set(NIFTY_100_UNIVERSE) | set(NIFTY_100_HISTORICAL_ADDITIONS))


