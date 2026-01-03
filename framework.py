import os
import math
import sqlite3
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Suppress sklearn FutureWarning about unfitted Pipeline instances
# This warning is a known issue with sklearn's Pipeline in GridSearchCV and doesn't affect correctness
warnings.filterwarnings("ignore", message=".*Pipeline instance is not fitted yet.*", category=FutureWarning)

# Optional GPU acceleration
try:
    from util.gpu_acceleration import enable_gpu, create_gpu_model_specs, GPU_AVAILABLE, get_gpu_device_info
except ImportError:
    GPU_AVAILABLE = False
    enable_gpu = lambda verbose=True: None
    create_gpu_model_specs = None
    get_gpu_device_info = lambda: {}

# Data quality and temporal outlier utilities
try:
    from util.temporal_outlier_removal import clean_temporal_outliers
    from util.data_quality import apply_all_imputation, validate_fundamentals_integrity, clean_fundamentals
    DATA_QUALITY_AVAILABLE = True
except ImportError:
    DATA_QUALITY_AVAILABLE = False
    clean_temporal_outliers = None
    apply_all_imputation = None
    validate_fundamentals_integrity = None
    clean_fundamentals = None


# ---------------------------- CONFIGURATION --------------------------------- #

# EDGAR database (read-only source)
EDGAR_DB_PATH = Path(__file__).parent / "scrape_fundamentals" / "fundamentals.db"

# Separate database for analysis (all processed data)
DB_PATH = "equity_research.db"

# Approximate trading days for horizons: 6, 12, 18, 24, 36 months
LABEL_HORIZONS = {
    "6m": 126,
    "12m": 252,
    "18m": 378,
    "24m": 504,
    "36m": 756,
}


MIN_TRAIN_YEARS = 3   # minimum look-back for training in rolling-origin
TEST_WINDOW_DAYS = 252  # length of each test window in rolling-origin

RANDOM_STATE = 42

# Data sufficiency thresholds
MIN_FUNDAMENTALS_PER_TICKER = 8  # Minimum quarterly reports (roughly 2 years of data)
MIN_FUNDAMENTALS_REPORT_TYPES = {"10-Q"}  


# ---------------------------- DB UTILITIES ---------------------------------- #

def check_ticker_data_completeness(ticker: str, db_path: str = DB_PATH) -> Dict[str, any]:
    """
    Check if a ticker has sufficient fundamental data in the database.
    
    Returns a dictionary with:
        - is_complete (bool): Whether data is sufficient for the ticker
        - num_fundamentals (int): Number of fundamental reports found
        - report_types (set): Types of reports found (10-K, 10-Q)
        - date_range (tuple): (earliest_date, latest_date) if data exists
        - reason (str): Explanation of why data is or isn't complete
    
    Data is considered complete if:
        1. Ticker exists in the fundamentals table
        2. At least MIN_FUNDAMENTALS_PER_TICKER reports exist
        3. Has both annual (10-K) and quarterly (10-Q) reports
    """
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Query fundamentals for the ticker
        query = """
        SELECT 
            COUNT(*) as total_count,
            COUNT(DISTINCT form_type) as form_type_count,
            GROUP_CONCAT(DISTINCT form_type) as report_types,
            MIN(fiscal_end_date) as earliest_date,
            MAX(fiscal_end_date) as latest_date
        FROM fundamentals
        WHERE ticker = ?
        """
        
        cursor.execute(query, (ticker,))
        result = cursor.fetchone()
        conn.close()
        
        if result is None or result[0] == 0:
            return {
                "is_complete": False,
                "num_fundamentals": 0,
                "report_types": set(),
                "date_range": None,
                "reason": f"No fundamental data found for {ticker}"
            }
        
        num_fundamentals = result[0]
        report_types = set(result[2].split(",")) if result[2] else set()
        earliest_date = result[3]
        latest_date = result[4]
        
        # Check if we have sufficient quantity
        if num_fundamentals < MIN_FUNDAMENTALS_PER_TICKER:
            return {
                "is_complete": False,
                "num_fundamentals": num_fundamentals,
                "report_types": report_types,
                "date_range": (earliest_date, latest_date),
                "reason": f"Only {num_fundamentals} reports (need ≥ {MIN_FUNDAMENTALS_PER_TICKER})"
            }
        
        # Check if we have both report types
        missing_types = MIN_FUNDAMENTALS_REPORT_TYPES - report_types
        if missing_types:
            return {
                "is_complete": False,
                "num_fundamentals": num_fundamentals,
                "report_types": report_types,
                "date_range": (earliest_date, latest_date),
                "reason": f"Missing report types: {', '.join(missing_types)}"
            }
        
        # All checks passed
        return {
            "is_complete": True,
            "num_fundamentals": num_fundamentals,
            "report_types": report_types,
            "date_range": (earliest_date, latest_date),
            "reason": f"[COMPLETE] {num_fundamentals} reports from {earliest_date} to {latest_date}"
        }
    
    except Exception as e:
        return {
            "is_complete": False,
            "num_fundamentals": 0,
            "report_types": set(),
            "date_range": None,
            "reason": f"Error checking data: {str(e)}"
        }


def init_db(db_path: str = DB_PATH):
    """
    Create or verify SQLite schema for the project.
    Supports both EDGAR fundamentals.db and framework-created databases.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Companies table (unified schema)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS companies (
        ticker TEXT PRIMARY KEY,
        cik TEXT UNIQUE,
        name TEXT,
        company_name TEXT,
        sector TEXT,
        industry TEXT,
        first_trade_date TEXT,
        last_trade_date TEXT,
        is_active INTEGER
    );
    """)

    # Daily prices
    cur.execute("""
    CREATE TABLE IF NOT EXISTS prices (
        ticker TEXT,
        trade_date TEXT,
        open REAL,
        high REAL,
        low REAL,
        close REAL,
        adj_close REAL,
        volume REAL,
        PRIMARY KEY (ticker, trade_date)
    );
    """)

    # Fundamentals: quarterly data (merged from EDGAR + yfinance)
    # Columns align with EDGAR fundamentals table but accept data from both sources
    cur.execute("""
    CREATE TABLE IF NOT EXISTS fundamentals (
        ticker TEXT,
        form_type TEXT,            -- '10-K' or '10-Q'
        fiscal_year INTEGER,
        fiscal_period TEXT,        -- 'Q1', 'Q2', 'Q3', 'Q4', 'FY'
        fiscal_end_date TEXT,      -- period_end_date
        as_of_date TEXT,           -- filing_date + lag_days (45/2 days)
        revenue REAL,
        net_income REAL,
        total_assets REAL,
        total_liabilities REAL,
        equity REAL,
        operating_cf REAL,
        free_cashflow REAL,
        current_assets REAL,
        current_liabilities REAL,
        capex REAL,\n        shares_outstanding REAL,
        gross_profit REAL,
        operating_income REAL,
        ebitda REAL,
        debt REAL,
        cash REAL,
        data_source TEXT,          -- 'yfinance' or 'edgar'
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (ticker, fiscal_end_date)
    );
    """)

    # Engineered features: wide (per ticker, as-of-date)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS features (
        ticker TEXT,
        as_of_date TEXT,
        sector TEXT,
        industry TEXT,
        profit_margin REAL,
        leverage_ratio REAL,
        current_ratio REAL,
        revenue_growth_yoy REAL,
        asset_growth_yoy REAL,
        capex_to_assets REAL,
        earnings_yield REAL,
        book_to_price REAL,
        volatility_6m REAL,
        ev_to_ebitda REAL,
        net_debt_to_ebitda REAL,
        valuation_x_solvency REAL,
        roe REAL,
        momentum_12m REAL,
        profitability_x_momentum REAL,
        piotroski_f REAL,
        altman_z REAL,
        beneish_m REAL,
        normalized_pe REAL,
        normalized_ps REAL,
        v_score REAL,
        price_implied_growth_gap REAL,
        accrual_vol_ratio REAL,
        operating_leverage_snap REAL,
        capex_to_depr_gap REAL,
        rev_ar_growth_gap REAL,
        -- standardized versions (sector-wise z-scores)
        z_profit_margin REAL,
        z_leverage_ratio REAL,
        z_current_ratio REAL,
        z_revenue_growth_yoy REAL,
        z_asset_growth_yoy REAL,
        z_capex_to_assets REAL,
        z_earnings_yield REAL,
        z_book_to_price REAL,
        z_volatility_6m REAL,
        PRIMARY KEY (ticker, as_of_date)
    );
    """)

    # Labels: forward log returns for multiple horizons
    cur.execute("""
    CREATE TABLE IF NOT EXISTS labels (
        ticker TEXT,
        as_of_date TEXT,
        logret_6m REAL,
        logret_12m REAL,
        logret_18m REAL,
        logret_24m REAL,
        logret_36m REAL,
        alpha_6m REAL,
        alpha_12m REAL,
        alpha_18m REAL,
        alpha_24m REAL,
        alpha_36m REAL,
        PRIMARY KEY (ticker, as_of_date)
    );
    """)

    # Market trends: macro features computed at trading dates
    cur.execute("""
    CREATE TABLE IF NOT EXISTS market_trends (
        trade_date TEXT PRIMARY KEY,
        spx_level REAL,
        spx_return_1d REAL,
        spx_return_1m REAL,
        spx_return_3m REAL,
        spx_return_6m REAL,
        spx_return_12m REAL,
        spx_volatility_realized_6m REAL,
        spx_volatility_realized_12m REAL,
        spx_trend_strength_6m REAL,
        spx_momentum_signal REAL,
        market_breadth_proxy REAL,
        vix_proxy_volatility REAL
    );
    """)

    # Industry predictions: aggregated metrics by industry and date
    cur.execute("""
    CREATE TABLE IF NOT EXISTS industry_predictions (
        trade_date TEXT,
        industry TEXT,
        industry_median_profit_margin REAL,
        industry_median_leverage_ratio REAL,
        industry_median_current_ratio REAL,
        industry_median_revenue_growth_yoy REAL,
        industry_median_asset_growth_yoy REAL,
        industry_median_earnings_yield REAL,
        industry_momentum_1m REAL,
        industry_momentum_3m REAL,
        industry_momentum_6m REAL,
        n_companies_in_industry INTEGER,
        PRIMARY KEY (trade_date, industry)
    );
    """)

    # Enhanced features table with earnings quality metrics
    cur.execute("""
    CREATE TABLE IF NOT EXISTS features_enhanced (
        ticker TEXT,
        as_of_date TEXT,
        sector TEXT,
        industry TEXT,
        -- Original raw features
        profit_margin REAL,
        leverage_ratio REAL,
        current_ratio REAL,
        revenue_growth_yoy REAL,
        asset_growth_yoy REAL,
        capex_to_assets REAL,
        earnings_yield REAL,
        book_to_price REAL,
        volatility_6m REAL,
        ev_to_ebitda REAL,
        net_debt_to_ebitda REAL,
        valuation_x_solvency REAL,
        roe REAL,
        momentum_12m REAL,
        profitability_x_momentum REAL,
        piotroski_f REAL,
        altman_z REAL,
        beneish_m REAL,
        normalized_pe REAL,
        normalized_ps REAL,
        v_score REAL,
        price_implied_growth_gap REAL,
        accrual_vol_ratio REAL,
        operating_leverage_snap REAL,
        capex_to_depr_gap REAL,
        rev_ar_growth_gap REAL,
        -- Original standardized features
        z_profit_margin REAL,
        z_leverage_ratio REAL,
        z_current_ratio REAL,
        z_revenue_growth_yoy REAL,
        z_asset_growth_yoy REAL,
        z_capex_to_assets REAL,
        z_earnings_yield REAL,
        z_book_to_price REAL,
        z_volatility_6m REAL,
        -- Earnings quality metrics (raw and standardized)
        accruals_ratio REAL,
        cash_flow_quality REAL,
        earnings_persistence REAL,
        cash_earnings_ratio REAL,
        operating_leverage REAL,
        cash_conversion_efficiency REAL,
        revenue_quality REAL,
        ebitda_to_net_income REAL,
        free_cash_flow_to_net_income REAL,
        depreciation_to_assets REAL,
        z_accruals_ratio REAL,
        z_cash_flow_quality REAL,
        z_earnings_persistence REAL,
        z_cash_earnings_ratio REAL,
        z_operating_leverage REAL,
        z_cash_conversion_efficiency REAL,
        z_revenue_quality REAL,
        z_ebitda_to_net_income REAL,
        z_free_cash_flow_to_net_income REAL,
        z_depreciation_to_assets REAL,
        -- Relative to industry (outperformance signals)
        rel_to_industry_profit_margin REAL,
        rel_to_industry_leverage REAL,
        rel_to_industry_earnings_yield REAL,
        PRIMARY KEY (ticker, as_of_date)
    );
    """)

    conn.commit()
    conn.close()



# ---------------------------- DATA INGESTION -------------------------------- #

def fetch_company_metadata(ticker: str) -> Dict:
    """Fetch basic metadata (name, sector, industry) via yfinance."""
    tk = yf.Ticker(ticker)
    info = tk.info or {}
    return {
        "ticker": ticker,
        "name": info.get("shortName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
    }


def fetch_price_history(ticker: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """Fetch daily OHLCV prices with adjusted close."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if df.empty:
        return df
    
    # Handle MultiIndex columns (from yfinance when downloading single ticker)
    if isinstance(df.columns, pd.MultiIndex):
        # MultiIndex has (Price, Ticker) structure - flatten to just Price
        df.columns = df.columns.get_level_values(0)
    
    df = df.reset_index()
    
    # Standardize column names (yfinance can return different case)
    df.columns = df.columns.str.lower()
    
    # Map yfinance column names to our schema
    rename_map = {
        "date": "trade_date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "adj close": "adj_close",
        "volume": "volume"
    }
    
    # Only rename columns that exist
    existing_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=existing_renames)
    
    # Verify all required columns are present
    required_cols = ["trade_date", "open", "high", "low", "close", "adj_close", "volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"WARNING: Missing columns {missing} for {ticker}. Available: {list(df.columns)}")
        return pd.DataFrame()
    
    df["ticker"] = ticker
    return df[["ticker", "trade_date", "open", "high", "low", "close", "adj_close", "volume"]]





def fetch_edgar_fundamentals(ticker: str, conn_edgar: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """
    Fetch fundamentals from EDGAR database (if available).
    Returns DataFrame matching the quarterly fundamentals schema.
    """
    # Try to get EDGAR connection
    should_close_conn = False
    if conn_edgar is None:
        if not EDGAR_DB_PATH.exists():
            return pd.DataFrame()
        try:
            conn_edgar = sqlite3.connect(str(EDGAR_DB_PATH))
            should_close_conn = True
        except Exception as e:
            return pd.DataFrame()
    
    try:
        # Query EDGAR fundamentals table
        # EDGAR schema has columns with nullable values
        query = """
        SELECT 
            ticker,
            form_type,
            fiscal_year,
            fiscal_period,
            fiscal_end_date,
            as_of_date,
            revenue,
            net_income,
            total_assets,
            total_liabilities,
            equity,
            operating_cf,
            free_cashflow,
            current_assets,
            current_liabilities,
            capex,
            shares_outstanding,
            gross_profit,
            operating_income,
            ebitda,
            debt,
            cash
        FROM fundamentals
        WHERE ticker = ?
        ORDER BY fiscal_end_date
        """
        df = pd.read_sql(query, conn_edgar, params=(ticker,))
        if not df.empty:
            # Convert date strings to proper format
            df["fiscal_end_date"] = pd.to_datetime(df["fiscal_end_date"]).dt.strftime("%Y-%m-%d")
            df["as_of_date"] = pd.to_datetime(df["as_of_date"]).dt.strftime("%Y-%m-%d")
            df["data_source"] = "edgar"
            return df
    except Exception as e:
        pass
    finally:
        # Close connection if we created it
        if should_close_conn and conn_edgar is not None:
            conn_edgar.close()
    
    return pd.DataFrame()


def merge_fundamentals_with_priority(ticker: str, db_path: str = DB_PATH) -> pd.DataFrame:
    """
    Fetch fundamentals from EDGAR database only.
    
    Returns DataFrame ready for database insertion, with all columns from EDGAR
    fundamentals table matching the framework schema.
    """
    # Fetch EDGAR fundamentals
    edgar_fund = fetch_edgar_fundamentals(ticker)
    
    if edgar_fund.empty:
        # No EDGAR data available
        return pd.DataFrame()
    
    # Ensure consistent column order and types
    edgar_fund["ticker"] = ticker
    # Use the where method to replace NaN with None
    edgar_fund = edgar_fund.where(pd.notna(edgar_fund), None)
    
    return edgar_fund


def ingest_ticker(ticker: str, start: str, db_path: str = DB_PATH, skip_if_complete: bool = True):
    """
    Ingest one ticker: company, prices, fundamentals into SQLite.
    Uses EDGAR database for fundamentals and yfinance for prices.
    
    Args:
        ticker: Stock ticker symbol
        start: Start date for price history
        db_path: Path to SQLite database
        skip_if_complete: If True, skip ingestion if ticker already has sufficient data
    """
    
    # Check if ticker data is already complete
    if skip_if_complete:
        completeness = check_ticker_data_completeness(ticker, db_path=db_path)
        if completeness["is_complete"]:
            print(f"{ticker}: {completeness['reason']} (skipping ingestion)")
            return completeness
        else:
            print(f"{ticker}: {completeness['reason']} (will fetch data)")

    conn = sqlite3.connect(db_path)

    # COMPANY: Use "replace" if already exists to update metadata
    try:
        meta = fetch_company_metadata(ticker)
        if not meta or not meta.get("ticker"):
            print(f"WARNING: Could not fetch metadata for {ticker}")
            meta = {"ticker": ticker, "name": None, "sector": None, "industry": None}
    except Exception as e:
        print(f"ERROR fetching metadata for {ticker}: {e}")
        meta = {"ticker": ticker, "name": None, "sector": None, "industry": None}
    
    try:
        prices = fetch_price_history(ticker, start=start)
    except Exception as e:
        print(f"ERROR fetching price history for {ticker}: {e}")
        conn.close()
        return
    
    if prices.empty:
        print(f"No prices for {ticker}, skipping.")
        conn.close()
        return

    meta["first_trade_date"] = str(pd.to_datetime(prices["trade_date"]).min().date())
    meta["last_trade_date"] = str(pd.to_datetime(prices["trade_date"]).max().date())
    meta["is_active"] = 1

    # Use "replace" for individual record to handle upsert (insert or update)
    # But keep existing data for other tickers
    existing_companies = pd.read_sql(
        "SELECT * FROM companies WHERE ticker = ?",
        conn,
        params=(ticker,)
    )
    
    if not existing_companies.empty:
        # Delete and re-insert (to update metadata)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM companies WHERE ticker = ?", (ticker,))
        conn.commit()
    
    # Insert the company record
    pd.DataFrame([meta]).to_sql("companies", conn, if_exists="append", index=False)
    print(f"  Inserted company metadata for {ticker}")

    # PRICES: Only insert new prices (skip duplicates by ticker-date)
    # First, get existing price dates for this ticker
    existing_prices = pd.read_sql(
        "SELECT DISTINCT trade_date FROM prices WHERE ticker = ?",
        conn,
        params=(ticker,)
    )
    existing_dates = set(existing_prices["trade_date"].values) if not existing_prices.empty else set()
    
    # Filter to only new prices (convert trade_date to string for comparison)
    prices["trade_date"] = prices["trade_date"].astype(str)
    new_prices = prices[~prices["trade_date"].isin(existing_dates)]
    
    if not new_prices.empty:
        new_prices.to_sql("prices", conn, if_exists="append", index=False)
        print(f"  Added {len(new_prices)} price records for {ticker}")
    else:
        print(f"  No new price records for {ticker}")

    # FUNDAMENTALS: Merge yfinance and EDGAR with yfinance priority
    fundamentals = merge_fundamentals_with_priority(ticker, db_path=db_path)
    if not fundamentals.empty:
        # Ensure required columns exist
        required_cols = [
            "ticker", "form_type", "fiscal_year", "fiscal_period", "fiscal_end_date",
            "as_of_date", "revenue", "net_income", "total_assets", "total_liabilities",
            "equity", "operating_cf", "free_cashflow", "current_assets",
            "current_liabilities", "capex", "shares_outstanding", "gross_profit",
            "operating_income", "ebitda", "debt", "cash", "data_source"
        ]
        for col in required_cols:
            if col not in fundamentals.columns:
                fundamentals[col] = None
        
        # Select only required columns for insertion
        fundamentals = fundamentals[required_cols]
        
        # Get existing fundamentals for this ticker
        existing_fundamentals = pd.read_sql(
            "SELECT DISTINCT fiscal_end_date FROM fundamentals WHERE ticker = ?",
            conn,
            params=(ticker,)
        )
        
        if not existing_fundamentals.empty:
            existing_dates = set(existing_fundamentals["fiscal_end_date"].values)
            new_fundamentals = fundamentals[~fundamentals["fiscal_end_date"].isin(existing_dates)]
        else:
            new_fundamentals = fundamentals
        
        if not new_fundamentals.empty:
            new_fundamentals.to_sql("fundamentals", conn, if_exists="append", index=False)
            print(f"  Added {len(new_fundamentals)} fundamental records for {ticker}")
        else:
            print(f"  No new fundamental records for {ticker}")
    else:
        print(f"  No EDGAR fundamentals found for {ticker}")

    conn.close()
    print(f"Ingestion complete for {ticker}")
    return True  # Indicate successful ingestion


# ------------------------- LABEL CONSTRUCTION -------------------------------- #

def compute_labels_for_ticker(prices: pd.DataFrame,
                              benchmark_prices: pd.DataFrame,
                              horizons: Dict[str, int] = LABEL_HORIZONS) -> pd.DataFrame:
    """
    Compute forward log returns and benchmark-relative alpha.
    Alpha = stock forward log return - benchmark forward log return.
    
    prices: DataFrame with columns ['ticker', 'trade_date', 'adj_close']
    benchmark_prices: DataFrame with columns ['trade_date', 'adj_close'] for the chosen benchmark
    """
    df = prices.sort_values("trade_date").copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df.set_index("trade_date", inplace=True)

    # Prepare benchmark series aligned on dates (pad to handle non-overlapping calendars)
    bench = benchmark_prices.sort_values("trade_date").copy()
    bench["trade_date"] = pd.to_datetime(bench["trade_date"])
    bench = bench.set_index("trade_date")

    for label_name, horizon_days in horizons.items():
        future_price = df["adj_close"].shift(-horizon_days)
        df[f"logret_{label_name}"] = np.log(future_price / df["adj_close"])

        # Benchmark forward returns (pad to align dates)
        bench_future = bench["adj_close"].reindex(df.index, method="pad").shift(-horizon_days)
        bench_aligned = bench["adj_close"].reindex(df.index, method="pad")
        df[f"benchret_{label_name}"] = np.log(bench_future / bench_aligned)
        df[f"alpha_{label_name}"] = df[f"logret_{label_name}"] - df[f"benchret_{label_name}"]

    df.reset_index(inplace=True)
    keep_cols = ["ticker", "trade_date"]
    for k in horizons.keys():
        keep_cols.extend([f"logret_{k}", f"benchret_{k}", f"alpha_{k}"])
    return df[keep_cols]


DEFAULT_BENCHMARK = "SPY"  # primary market benchmark if industry/sector not mapped

# Basic sector → ETF mapping (can be extended with specific industry ETFs)
SECTOR_BENCHMARK_MAP = {
    "CONSUMER CYCLICAL": "XLY",
    "CONSUMER DEFENSIVE": "XLP",
    "ENERGY": "XLE",
    "FINANCIAL SERVICES": "XLF",
    "HEALTHCARE": "XLV",
    "INDUSTRIALS": "XLI",
    "BASIC MATERIALS": "XLB",
    "TECHNOLOGY": "XLK",
    "UTILITIES": "XLU",
    "COMMUNICATION SERVICES": "XLC",
    "REAL ESTATE": "XLRE",
}

# Optional industry-specific overrides (empty for now; populated with known ETFs if desired)
INDUSTRY_BENCHMARK_MAP = {
    # Example: "SEMICONDUCTORS": "SOXX",
}


def resolve_benchmark_ticker(sector: Optional[str], industry: Optional[str]) -> str:
    """
    Resolve the benchmark ETF ticker given sector/industry metadata.
    Priority: industry-specific map > sector map > DEFAULT_BENCHMARK.
    """
    if industry:
        key = str(industry).strip().upper()
        if key in INDUSTRY_BENCHMARK_MAP:
            return INDUSTRY_BENCHMARK_MAP[key]
    if sector:
        key = str(sector).strip().upper()
        if key in SECTOR_BENCHMARK_MAP:
            return SECTOR_BENCHMARK_MAP[key]
    return DEFAULT_BENCHMARK


def create_labels_table(db_path: str = DB_PATH):
    """Compute and populate labels for all tickers in database using forward alpha vs benchmark."""
    conn = sqlite3.connect(db_path)

    try:
        tickers = pd.read_sql("SELECT DISTINCT ticker FROM prices", conn)["ticker"].tolist()
    except Exception as e:
        print(f"ERROR querying tickers from prices: {e}")
        conn.close()
        return
    
    if not tickers:
        print("WARNING: No tickers found in prices table - skipping label creation")
        conn.close()
        return

    # Load prices once (used for benchmark reuse)
    all_prices = pd.read_sql("SELECT ticker, trade_date, adj_close FROM prices", conn)
    if all_prices.empty:
        print("WARNING: No price data available for labels.")
        conn.close()
        return
    all_prices["trade_date"] = pd.to_datetime(all_prices["trade_date"])

    # Load company metadata for sector/industry to map benchmarks
    try:
        comp_meta = pd.read_sql("SELECT ticker, sector, industry FROM companies", conn)
    except Exception:
        comp_meta = pd.DataFrame(columns=["ticker", "sector", "industry"])

    # Build benchmark mapping per ticker
    benchmark_map = {}
    for _, row in comp_meta.iterrows():
        benchmark_map[row["ticker"]] = resolve_benchmark_ticker(row.get("sector"), row.get("industry"))
    # Ensure every ticker has a mapping
    for t in tickers:
        if t not in benchmark_map:
            benchmark_map[t] = DEFAULT_BENCHMARK

    # Determine which benchmark tickers we need and ensure we have price history for each
    bench_tickers = set(benchmark_map.values())
    bench_price_cache: Dict[str, pd.DataFrame] = {}
    min_trade_date = all_prices["trade_date"].min()

    for bt in bench_tickers:
        existing = all_prices[all_prices["ticker"] == bt].copy()
        if not existing.empty:
            bench_price_cache[bt] = existing[["trade_date", "adj_close"]].copy()
            continue

        # Fetch benchmark prices if not already in DB
        try:
            fetched = fetch_price_history(bt, start=str(min_trade_date.date()))
        except Exception as e:
            print(f"WARNING: Could not fetch benchmark prices for {bt}: {e}")
            continue

        if fetched.empty:
            print(f"WARNING: No price data returned for benchmark {bt}")
            continue

        fetched["trade_date"] = pd.to_datetime(fetched["trade_date"])
        bench_price_cache[bt] = fetched[["trade_date", "adj_close"]].copy()

        # Optionally persist benchmark prices for reuse
        try:
            fetched_to_store = fetched.copy()
            fetched_to_store["trade_date"] = fetched_to_store["trade_date"].dt.strftime("%Y-%m-%d")
            fetched_to_store.to_sql("prices", conn, if_exists="append", index=False)
        except Exception:
            pass

    all_labels = []

    for t in tickers:
        try:
            prices = pd.read_sql(
                "SELECT ticker, trade_date, adj_close FROM prices WHERE ticker = ? ORDER BY trade_date",
                conn, params=(t,)
            )
            if prices.empty:
                print(f"  {t}: No price data")
                continue
            bench_ticker = benchmark_map.get(t, DEFAULT_BENCHMARK)
            bench_prices = bench_price_cache.get(bench_ticker)
            if bench_prices is None or bench_prices.empty:
                # Last resort: try default benchmark from DB if available
                fallback = bench_price_cache.get(DEFAULT_BENCHMARK)
                if fallback is None or fallback.empty:
                    print(f"  {t}: No benchmark prices available for {bench_ticker} or fallback {DEFAULT_BENCHMARK}")
                    continue
                bench_prices = fallback

            lbl = compute_labels_for_ticker(prices, bench_prices)
            lbl.rename(columns={"trade_date": "as_of_date"}, inplace=True)
            # Drop intermediate benchmark return columns before storing
            bench_cols = [c for c in lbl.columns if c.startswith("benchret_")]
            lbl = lbl.drop(columns=bench_cols, errors="ignore")
            all_labels.append(lbl)
            print(f"  {t}: Computed labels for {len(lbl)} dates")
        except Exception as e:
            print(f"  {t}: ERROR computing labels: {e}")
            continue

    if all_labels:
        labels_df = pd.concat(all_labels, ignore_index=True)
        labels_df.to_sql("labels", conn, if_exists="replace", index=False)
        print(f"Labels computed and stored: {len(labels_df)} total rows")
    else:
        print("WARNING: No labels could be computed from available price data")

    conn.close()


# ----------------------- FEATURE ENGINEERING --------------------------------- #

TRADING_DAYS_PER_YEAR = 252


def rolling_max_drawdown(returns: pd.Series, window: int) -> pd.Series:
    """
    Rolling maximum drawdown (on cumulative returns) over a fixed window length.
    returns: daily log returns (or simple returns, any additive OK)
    """
    # Convert to cumulative index (starting at 1)
    cum = (returns + 1).cumprod()

    # We'll compute drawdown over rolling window using apply (slow but clear).
    def _window_dd(x):
        peak = x.cummax()
        dd = x / peak - 1.0
        return dd.min()

    # Align windows by using the cumulative index 'cum'
    roll_dd = cum.rolling(window=window, min_periods=window).apply(_window_dd, raw=False)
    return roll_dd


def compute_sp500_macro_features(start_date: str,
                                 end_date: str,
                                 degree: int = 3,
                                 trend_window_years: int = 20,
                                 long_window_years: int = 3) -> pd.DataFrame:
    """
    Compute macro features from S&P 500 (^GSPC):

    For each date t:

    - Fit a degree-k polynomial to log(adj_close) over the last `trend_window_years` of data.
      -> Compute first and second derivative at t:
         * spx_trend_d1  (approx drift / growth)
         * spx_trend_d2  (approx acceleration of drift)
         * spx_trend_gap (actual log price minus fitted log price at t)

    - Compute long-horizon stats over last `long_window_years`:
         * spx_3y_vol      (annualized realized vol)
         * spx_3y_sharpe   (annualized Sharpe, rf ≈ 0)
         * spx_3y_max_dd   (rolling max drawdown)

    Returns a DataFrame indexed by date, with columns:
        as_of_date, spx_level, spx_trend_d1, spx_trend_d2, spx_trend_gap,
        spx_3y_vol, spx_3y_sharpe, spx_3y_max_dd
    """
    trend_window = int(trend_window_years * TRADING_DAYS_PER_YEAR)
    # 1) Download S&P data
    spx = yf.download("^GSPC", start=start_date-pd.Timedelta(trend_window), end=end_date, auto_adjust=False, progress=False)
    if spx.empty:
        raise ValueError("No S&P 500 data retrieved; check dates / connection.")

    spx = spx.reset_index().rename(columns={"Date": "as_of_date", "Adj Close": "adj_close"})
    spx = spx[["as_of_date", "adj_close"]].copy()
    spx["as_of_date"] = pd.to_datetime(spx["as_of_date"])
    spx = spx.sort_values("as_of_date").reset_index(drop=True)

    # 2) Daily log returns
    spx["log_ret"] = np.log(spx["adj_close"] / spx["adj_close"].shift(1))

    # # 3) Long-horizon windows (e.g. 3 years)
    # long_window = int(long_window_years * TRADING_DAYS_PER_YEAR)

    # # 3a) 3-year realized volatility (annualized)
    # rolling_std = spx["log_ret"].rolling(window=long_window, min_periods=long_window).std()
    # spx["spx_3y_vol"] = rolling_std * np.sqrt(TRADING_DAYS_PER_YEAR)

    # # 3b) 3-year Sharpe (annualized, rf ≈ 0)
    # rolling_mean = spx["log_ret"].rolling(window=long_window, min_periods=long_window).mean()
    # spx["spx_3y_sharpe"] = (rolling_mean / rolling_std) * np.sqrt(TRADING_DAYS_PER_YEAR)

    # # 3c) 3-year max drawdown on cumulative returns
    # spx["spx_3y_max_dd"] = rolling_max_drawdown(spx["log_ret"], window=long_window)

    # 4) 10-year polynomial trend & derivatives
    n = len(spx)

    trend_d1 = np.full(n, np.nan)
    trend_d2 = np.full(n, np.nan)
    trend_gap = np.full(n, np.nan)

    for i in range(n):
        if i < trend_window - 1:
            continue  # not enough history yet

        # Use trailing 10-year window
        window_slice = slice(i - trend_window + 1, i + 1)
        win = spx.iloc[window_slice]

        # Time axis in years from start of window
        t = (win["as_of_date"] - win["as_of_date"].iloc[0]).dt.days.values / 365.25
        y = np.log(win["adj_close"].values)

        # Fit sine function to log price: y = A * sin(B * t + C) + D
        try:
            from scipy.optimize import curve_fit
            
            def sine_func(t, A, B, C, D):
                return A * np.sin(B * t + C) + D
            
            # Initial guess
            y_mean = np.mean(y)
            y_amp = (np.max(y) - np.min(y)) / 2
            p0 = [y_amp, 1.0, 0.0, y_mean]
            
            # Fit sine function
            popt, _ = curve_fit(sine_func, t, y, p0=p0, maxfev=5000)
            A, B, C, D = popt
        except (ValueError, TypeError, RuntimeError):
            continue  # numerical issue, leave NaNs

        # Define sine function and its derivatives
        def sine_func_eval(t_val):
            return A * np.sin(B * t_val + C) + D
        
        def sine_deriv1(t_val):
            # d/dt[A * sin(B*t + C) + D] = A * B * cos(B*t + C)
            return A * B * np.cos(B * t_val + C)
        
        def sine_deriv2(t_val):
            # d²/dt²[A * sin(B*t + C) + D] = -A * B² * sin(B*t + C)
            return -A * B * B * np.sin(B * t_val + C)

        # Evaluate at last time point (current date)
        t_now = t[-1]
        y_fit_now = sine_func_eval(t_now)
        d1_now = sine_deriv1(t_now)
        d2_now = sine_deriv2(t_now)

        trend_d1[i] = d1_now         # ~ drift of log price per year
        trend_d2[i] = d2_now         # ~ acceleration of drift
        trend_gap[i] = y[-1] - y_fit_now   # mis-valuation vs smooth trend

    spx["spx_trend_d1"] = trend_d1
    spx["spx_trend_d2"] = trend_d2
    spx["spx_trend_gap"] = trend_gap
    spx.rename(columns={"adj_close": "spx_level"}, inplace=True)

    return spx[[
        "as_of_date",
        "spx_trend_d1",
        "spx_trend_d2",
        "spx_trend_gap"
        # "spx_3y_vol",
        # "spx_3y_sharpe",
        # "spx_3y_max_dd"
    ]]


def create_features_full_quarterly(db_path: str = DB_PATH):
    """
    Create features_full table with one entry per quarterly report (as-of date).
    For each entry, include the average stock price from the 2 weeks BEFORE the as-of date.
    
    IMPORTANT: Prices are from BEFORE the as-of date to avoid look-ahead bias.
    The as_of_date represents when fundamentals became known; we use prices 
    that were known at or before that date.
    
    This replaces the daily forward-filled features with quarterly snapshots.
    Uses a vectorized approach for efficiency.
    """
    conn = sqlite3.connect(db_path)
    
    # Load the features table (which has quarterly snapshots at period_end_date + lag)
    feat = pd.read_sql("SELECT * FROM features", conn)
    if feat.empty:
        print("No features available for features_full creation.")
        conn.close()
        return
    
    feat["as_of_date"] = pd.to_datetime(feat["as_of_date"])
    
    # Load all prices for average computation
    prices = pd.read_sql("SELECT ticker, trade_date, adj_close FROM prices", conn)
    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    
    # For each unique ticker-as_of_date combination, keep only first occurrence
    # (in case features table has duplicates due to merging)
    feat_dedup = feat.drop_duplicates(subset=["ticker", "as_of_date"], keep="first").reset_index(drop=True)
    
    # Initialize price_2w_avg column
    feat_dedup["price_2w_avg"] = np.nan
    
    # Process each ticker separately for efficiency
    for ticker in feat_dedup["ticker"].unique():
        feat_mask = feat_dedup["ticker"] == ticker
        prices_mask = prices["ticker"] == ticker
        
        ticker_feat = feat_dedup[feat_mask].copy()
        ticker_prices = prices[prices_mask].sort_values("trade_date").copy()
        
        if ticker_prices.empty:
            continue
        
        # For each as-of date in features, find prices in the 14-day window BEFORE it
        for idx in ticker_feat.index:
            as_of_date = ticker_feat.loc[idx, "as_of_date"]
            # Look back from 14 days before as_of_date, up to (but not including) as_of_date
            window_start = as_of_date - pd.Timedelta(days=14)
            
            # Get prices strictly BEFORE the as_of_date (not including it)
            window_mask = (ticker_prices["trade_date"] >= window_start) & (ticker_prices["trade_date"] < as_of_date)
            window_prices = ticker_prices[window_mask]
            
            if not window_prices.empty:
                avg_price = window_prices["adj_close"].mean()
                feat_dedup.loc[idx, "price_2w_avg"] = avg_price
    
    # Save to features_full with quarterly entries
    feat_dedup.to_sql("features_full", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    print(f"Created features_full table with {len(feat_dedup)} quarterly entries (one per report + lag).")


def attach_sp500_macro_to_features(db_path: str = DB_PATH):
    """Attach S&P 500 macro features to features table.
    For simplicity, we'll use placeholder/basic macro features.
    """
    conn = sqlite3.connect(db_path)

    # Load features
    feat = pd.read_sql("SELECT * FROM features", conn)
    feat["as_of_date"] = pd.to_datetime(feat["as_of_date"])
    
    # Get S&P 500 price data for the date range
    prices_dates = pd.read_sql(
        "SELECT DISTINCT trade_date FROM prices WHERE trade_date >= ? ORDER BY trade_date",
        conn,
        params=(feat["as_of_date"].min().strftime("%Y-%m-%d"),),
    )
    prices_dates["trade_date"] = pd.to_datetime(prices_dates["trade_date"])
    
    # Download S&P for macro features
    min_date_str = (feat["as_of_date"].min() - pd.Timedelta(days=252)).strftime("%Y-%m-%d")
    max_date_str = (feat["as_of_date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    
    try:
        spx = yf.download("^GSPC", start=min_date_str, end=max_date_str, auto_adjust=False, progress=False)
        if isinstance(spx.columns, pd.MultiIndex):
            spx.columns = spx.columns.get_level_values(0)
        spx = spx.reset_index()
        if "Date" in spx.columns:
            spx.rename(columns={"Date": "as_of_date"}, inplace=True)
        spx["as_of_date"] = pd.to_datetime(spx["as_of_date"])
        
        # Create simple macro features from S&P
        spx = spx.sort_values("as_of_date")
        spx["log_ret"] = np.log(spx["Adj Close"] / spx["Adj Close"].shift(1))
        
        # Rolling volatility (1-year)
        spx["spx_trend_d1"] = spx["log_ret"].rolling(window=252, min_periods=1).mean()
        spx["spx_trend_d2"] = spx["log_ret"].rolling(window=252, min_periods=1).std()
        spx["spx_trend_gap"] = spx["log_ret"].rolling(window=252, min_periods=1).skew()
        
        spx_macro = spx[["as_of_date", "spx_trend_d1", "spx_trend_d2", "spx_trend_gap"]].copy()
        
        # For each ticker-date in features, get the most recent S&P feature value
        merged_list = []
        for ticker in feat["ticker"].unique():
            feat_t = feat[feat["ticker"] == ticker].sort_values("as_of_date").reset_index(drop=True)
            
            # Merge using merge_asof
            merged_t = pd.merge_asof(
                feat_t[["ticker", "as_of_date"]].sort_values("as_of_date"),
                spx_macro.sort_values("as_of_date"),
                on="as_of_date",
                direction="backward"
            )
            
            # Merge back to get all feat_t columns
            merged_t = feat_t.merge(merged_t[["as_of_date", "spx_trend_d1", "spx_trend_d2", "spx_trend_gap"]], 
                                    on="as_of_date", how="left")
            merged_list.append(merged_t)
        
        merged = pd.concat(merged_list, ignore_index=True)
    except Exception as e:
        print(f"Warning: Could not attach S&P macro features: {e}")
        # If S&P fails, just copy features as-is with NaN macro columns
        merged = feat.copy()
        merged["spx_trend_d1"] = np.nan
        merged["spx_trend_d2"] = np.nan
        merged["spx_trend_gap"] = np.nan

    merged.to_sql("features_full", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    print("Added S&P 500 macro features to features_full table.")


def compute_market_trends(db_path: str = DB_PATH, start_date: str = "2005-01-01") -> pd.DataFrame:
    """
    Compute market trend and expectation features from S&P 500 and market proxies.
    
    Features computed:
    - spx_return_* : Returns over 1d, 1m, 3m, 6m, 12m windows
    - spx_volatility_realized_* : Annualized realized volatility
    - spx_trend_strength_* : Trend strength measured via slope of moving average
    - spx_momentum_signal : Composite momentum indicator (-1 to +1)
    - market_breadth_proxy : Proxy for market breadth (advance/decline)
    - vix_proxy_volatility : VIX proxy based on realized vol and skewness
    
    Returns DataFrame indexed by trade_date with all market trend features.
    Stores in market_trends table.
    """
    conn = sqlite3.connect(db_path)
    
    try:
        # Download S&P 500 data
        spx = yf.download("^GSPC", start=start_date, progress=False)
        if isinstance(spx.columns, pd.MultiIndex):
            spx.columns = spx.columns.get_level_values(0)
        spx = spx.reset_index()
        spx.rename(columns={"Date": "trade_date", "Adj Close": "adj_close"}, inplace=True)
        spx["trade_date"] = pd.to_datetime(spx["trade_date"]).dt.strftime("%Y-%m-%d")
        spx = spx[["trade_date", "adj_close"]].copy()
        spx = spx.sort_values("trade_date").reset_index(drop=True)
        
        # Compute daily log returns
        spx["log_ret"] = np.log(spx["adj_close"] / spx["adj_close"].shift(1))
        
        # 1) Returns over various horizons
        spx["spx_return_1d"] = spx["log_ret"]
        spx["spx_return_1m"] = spx["log_ret"].rolling(window=21, min_periods=1).sum()
        spx["spx_return_3m"] = spx["log_ret"].rolling(window=63, min_periods=1).sum()
        spx["spx_return_6m"] = spx["log_ret"].rolling(window=126, min_periods=1).sum()
        spx["spx_return_12m"] = spx["log_ret"].rolling(window=252, min_periods=1).sum()
        
        # 2) Realized volatility (annualized)
        spx["spx_volatility_realized_6m"] = spx["log_ret"].rolling(window=126, min_periods=1).std() * np.sqrt(252)
        spx["spx_volatility_realized_12m"] = spx["log_ret"].rolling(window=252, min_periods=1).std() * np.sqrt(252)
        
        # 3) Trend strength: compute slope of 20-day moving average
        ma_20 = spx["adj_close"].rolling(window=20, min_periods=1).mean()
        ma_50 = spx["adj_close"].rolling(window=50, min_periods=1).mean()
        spx["spx_trend_strength_6m"] = (ma_20 - ma_50) / ma_50  # Relative difference
        
        # 4) Momentum signal composite (-1 to +1)
        # Combines: return, trend, and momentum
        ma_200 = spx["adj_close"].rolling(window=200, min_periods=1).mean()
        price_above_ma = np.where(spx["adj_close"] > ma_200, 1, -1)
        momentum_3m = np.sign(spx["spx_return_3m"].fillna(0))
        
        spx["spx_momentum_signal"] = (price_above_ma + momentum_3m) / 2
        
        # 5) Market breadth proxy: measure of volatility regime
        # High volatility + negative skew = market stress
        ret_skew = spx["log_ret"].rolling(window=126, min_periods=1).skew()
        spx["market_breadth_proxy"] = np.where(
            (spx["spx_volatility_realized_6m"] > spx["spx_volatility_realized_6m"].quantile(0.75)) & 
            (ret_skew < 0),
            -1,  # Negative breadth (stress regime)
            np.where(spx["spx_volatility_realized_6m"] < spx["spx_volatility_realized_6m"].quantile(0.25),
                    1,   # Positive breadth (risk-on)
                    0)   # Neutral
        ).astype(float)
        
        # 6) VIX proxy: combination of realized vol and negative skewness
        vix_components = (
            spx["spx_volatility_realized_6m"].fillna(0) * 100 +
            np.abs(ret_skew.fillna(0)) * 10
        )
        spx["vix_proxy_volatility"] = vix_components
        
        # Keep only needed columns
        spx_level = spx["adj_close"]  # store for later
        spx = spx[[
            "trade_date", "spx_return_1d", "spx_return_1m", "spx_return_3m", 
            "spx_return_6m", "spx_return_12m",
            "spx_volatility_realized_6m", "spx_volatility_realized_12m",
            "spx_trend_strength_6m", "spx_momentum_signal",
            "market_breadth_proxy", "vix_proxy_volatility"
        ]].copy()
        spx.insert(1, "spx_level", spx_level)
        
        # Store in database
        spx.to_sql("market_trends", conn, if_exists="replace", index=False)
        conn.commit()
        print(f"Computed and stored {len(spx)} market trend records.")
        conn.close()
        return spx
        
    except Exception as e:
        print(f"Error computing market trends: {e}")
        conn.close()
        return pd.DataFrame()


def compute_industry_predictions(db_path: str = DB_PATH) -> pd.DataFrame:
    """
    Compute industry-level aggregated features and momentum predictions.
    
    For each (trade_date, industry) combination, computes:
    - Median fundamental ratios across all companies in industry
    - Industry momentum over 1m, 3m, 6m horizons
    - Count of active companies in industry
    
    Industry momentum is computed from median forward returns of companies
    in that industry.
    
    Stores results in industry_predictions table indexed by (trade_date, industry).
    """
    conn = sqlite3.connect(db_path)
    
    try:
        # Load features and labels
        features = pd.read_sql(
            "SELECT ticker, as_of_date, industry, profit_margin, leverage_ratio, "
            "current_ratio, revenue_growth_yoy, earnings_yield FROM features",
            conn
        )
        
        labels = pd.read_sql(
            "SELECT ticker, as_of_date, logret_6m FROM labels",
            conn
        )
        
        if features.empty or labels.empty:
            print("Warning: Insufficient data for industry predictions.")
            conn.close()
            return pd.DataFrame()
        
        # Merge features and labels for industry calculation
        industry_data = features.merge(labels, on=["ticker", "as_of_date"], how="inner")
        industry_data["as_of_date"] = pd.to_datetime(industry_data["as_of_date"])
        
        # Group by industry and as_of_date
        industry_agg = industry_data.groupby(["as_of_date", "industry"]).agg({
            "profit_margin": "median",
            "leverage_ratio": "median",
            "current_ratio": "median",
            "revenue_growth_yoy": "median",
            "earnings_yield": "median",
            "logret_6m": ["mean", "std", "count"],
            "ticker": "count"
        }).reset_index()
        
        # Flatten column names
        industry_agg.columns = [
            "as_of_date", "industry",
            "industry_median_profit_margin", "industry_median_leverage_ratio", 
            "industry_median_current_ratio", "industry_median_revenue_growth_yoy",
            "industry_median_earnings_yield",
            "industry_mean_6m_ret", "industry_std_6m_ret", "n_obs",
            "n_companies_in_industry"
        ]
        
        # Compute momentum over rolling windows
        # For each industry, compute mean returns over 1m (21d), 3m (63d), 6m (126d)
        industry_data_sorted = industry_data.sort_values(["industry", "as_of_date"])
        
        momentum_data = []
        for industry, group in industry_data_sorted.groupby("industry"):
            group = group.sort_values("as_of_date").reset_index(drop=True)
            
            # Compute rolling means
            group["industry_momentum_1m"] = group["logret_6m"].rolling(window=21, min_periods=1).mean()
            group["industry_momentum_3m"] = group["logret_6m"].rolling(window=63, min_periods=1).mean()
            group["industry_momentum_6m"] = group["logret_6m"].rolling(window=126, min_periods=1).mean()
            
            momentum_data.append(group[["as_of_date", "industry", "industry_momentum_1m", 
                                        "industry_momentum_3m", "industry_momentum_6m"]])
        
        if momentum_data:
            momentum_df = pd.concat(momentum_data, ignore_index=True)
            # Convert to daily by forward-filling
            momentum_daily = []
            for ind in momentum_df["industry"].unique():
                ind_data = momentum_df[momentum_df["industry"] == ind].copy()
                ind_data["trade_date"] = pd.to_datetime(ind_data["as_of_date"]).dt.strftime("%Y-%m-%d")
                momentum_daily.append(ind_data)
            
            momentum_df = pd.concat(momentum_daily, ignore_index=True)
        else:
            momentum_df = pd.DataFrame()
        
        # Merge momentum back to industry aggregates
        if not momentum_df.empty:
            industry_agg["as_of_date_str"] = industry_agg["as_of_date"].dt.strftime("%Y-%m-%d")
            momentum_df_agg = momentum_df.drop_duplicates(["as_of_date", "industry"])
            momentum_df_agg["as_of_date"] = pd.to_datetime(momentum_df_agg["as_of_date"])
            
            industry_agg = industry_agg.merge(
                momentum_df_agg[["as_of_date", "industry", "industry_momentum_1m", 
                               "industry_momentum_3m", "industry_momentum_6m"]],
                on=["as_of_date", "industry"],
                how="left"
            )
        
        # Convert to daily by forward-filling for each industry
        final_predictions = []
        for ind in industry_agg["industry"].unique():
            ind_data = industry_agg[industry_agg["industry"] == ind].sort_values("as_of_date").copy()
            ind_data["trade_date"] = ind_data["as_of_date"].dt.strftime("%Y-%m-%d")
            final_predictions.append(ind_data)
        
        if final_predictions:
            industry_predictions_df = pd.concat(final_predictions, ignore_index=True)
            
            # Select final columns for storage
            cols_to_keep = [
                "trade_date", "industry",
                "industry_median_profit_margin", "industry_median_leverage_ratio",
                "industry_median_current_ratio", "industry_median_revenue_growth_yoy",
                "industry_median_earnings_yield",
                "industry_momentum_1m", "industry_momentum_3m", "industry_momentum_6m",
                "n_companies_in_industry"
            ]
            
            industry_predictions_df = industry_predictions_df[[c for c in cols_to_keep if c in industry_predictions_df.columns]]
            
            # Store in database
            industry_predictions_df.to_sql("industry_predictions", conn, if_exists="replace", index=False)
            conn.commit()
            print(f"Computed and stored industry predictions for {industry_predictions_df['industry'].nunique()} industries across {industry_predictions_df['trade_date'].nunique()} dates.")
            conn.close()
            return industry_predictions_df
        else:
            print("No momentum data computed.")
            conn.close()
            return pd.DataFrame()
            
    except Exception as e:
        print(f"Error computing industry predictions: {e}")
        import traceback
        traceback.print_exc()
        conn.close()
        return pd.DataFrame()


def compute_earnings_quality_metrics(fundamentals_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute earnings quality metrics from fundamental data.
    
    Metrics computed (per company at each period):
    - accruals_ratio: (assets growth - depreciation) / lagged assets
    - cash_flow_quality: operating_cf / net_income (should be ~1 for high quality)
    - earnings_persistence: correlation of current earnings to prior periods
    - cash_earnings_ratio: operating_cf / (operating_cf + net_income)
    - operating_leverage: (EBIT growth) / (Revenue growth)
    - cash_conversion_efficiency: operating_cf / revenue
    - revenue_quality: (revenue growth - net_income growth) smoothness
    - ebitda_to_net_income: leverage of financial structure
    - free_cash_flow_to_net_income: FCF / NI sustainability measure
    - depreciation_to_assets: capital intensity (depreciation as % of assets)
    
    All metrics are computed where data is available, returning NaN otherwise.
    Metrics are then standardized within sector-date groups.
    
    Args:
        fundamentals_df: DataFrame with ticker, period_end_date, as_of_date and fundamental columns
    
    Returns:
        DataFrame with earnings quality metrics added
    """
    df = fundamentals_df.copy()
    
    # Ensure proper sorting for lagged calculations
    df = df.sort_values(["period_end_date", "ticker"]).reset_index(drop=True)
    
    def safe_div(num, den):
        num = pd.to_numeric(num, errors='coerce')
        den = pd.to_numeric(den, errors='coerce')
        return np.where((den == 0) | np.isnan(den) | np.isnan(num), np.nan, num / den)
    
    # 1) Accruals ratio: (current_assets - lagged_current_assets - depreciation) / lagged_assets
    if "total_assets" in df.columns:
        df["lagged_assets"] = df.groupby("ticker")["total_assets"].shift(1)
        df["asset_growth_yoy"] = df["total_assets"] - df["lagged_assets"]
        
        # Depreciation: approximated as (gross_profit - operating_income) or use capex as proxy
        if "gross_profit" in df.columns and "operating_income" in df.columns:
            df["depreciation"] = df["gross_profit"] - df["operating_income"]
        elif "capex" in df.columns:
            df["depreciation"] = df["capex"] * 0.5  # crude approximation
        else:
            df["depreciation"] = np.nan
        
        accruals = (df["asset_growth_yoy"] - df["depreciation"].fillna(0))
        df["accruals_ratio"] = safe_div(accruals, df["lagged_assets"])
    else:
        df["accruals_ratio"] = np.nan
    
    # 2) Cash flow quality: operating_cf / net_income
    if "operating_cf" in df.columns and "net_income" in df.columns:
        df["cash_flow_quality"] = safe_div(df["operating_cf"], df["net_income"])
    else:
        df["cash_flow_quality"] = np.nan
    
    # 3) Earnings persistence: use lagged earnings ratio (simplified)
    if "net_income" in df.columns:
        df["lagged_net_income"] = df.groupby("ticker")["net_income"].shift(1)
        df["earnings_persistence"] = safe_div(df["net_income"], df["lagged_net_income"])
    else:
        df["earnings_persistence"] = np.nan
    
    # 4) Cash earnings ratio: operating_cf / (operating_cf + net_income)
    if "operating_cf" in df.columns and "net_income" in df.columns:
        total_earnings = df["operating_cf"] + df["net_income"]
        df["cash_earnings_ratio"] = safe_div(df["operating_cf"], total_earnings)
    else:
        df["cash_earnings_ratio"] = np.nan
    
    # 5) Operating leverage: EBIT growth / Revenue growth
    if "operating_income" in df.columns and "revenue" in df.columns:
        ebit_growth = df.groupby("ticker")["operating_income"].pct_change()
        revenue_growth_yoy = df.groupby("ticker")["revenue"].pct_change()
        df["operating_leverage"] = safe_div(ebit_growth, revenue_growth_yoy)
    else:
        df["operating_leverage"] = np.nan
    
    # 6) Cash conversion efficiency: operating_cf / revenue
    if "operating_cf" in df.columns and "revenue" in df.columns:
        df["cash_conversion_efficiency"] = safe_div(df["operating_cf"], df["revenue"])
    else:
        df["cash_conversion_efficiency"] = np.nan
    
    # 7) Revenue quality: measure of earnings growth vs revenue growth smoothness
    # Higher = earnings grow faster than revenue (quality concern)
    if "revenue" in df.columns and "net_income" in df.columns:
        rev_growth = df.groupby("ticker")["revenue"].pct_change(periods=4)
        ni_growth = df.groupby("ticker")["net_income"].pct_change(periods=4)
        df["revenue_quality"] = safe_div(ni_growth - rev_growth, (rev_growth.abs() + ni_growth.abs()))
    else:
        df["revenue_quality"] = np.nan
    
    # 8) EBITDA to Net Income: higher = more depreciation/amortization (less cash earnings)
    if "ebitda" in df.columns and "net_income" in df.columns:
        df["ebitda_to_net_income"] = safe_div(df["ebitda"], df["net_income"])
    else:
        df["ebitda_to_net_income"] = np.nan
    
    # 9) Free cash flow to Net Income: sustainability and quality
    if "free_cashflow" in df.columns and "net_income" in df.columns:
        df["free_cash_flow_to_net_income"] = safe_div(df["free_cashflow"], df["net_income"])
    else:
        df["free_cash_flow_to_net_income"] = np.nan
    
    # 10) Depreciation to Assets: capital intensity measure
    if "depreciation" in df.columns and "total_assets" in df.columns:
        df["depreciation_to_assets"] = safe_div(df["depreciation"], df["total_assets"])
    else:
        df["depreciation_to_assets"] = np.nan
    
    # Drop temporary columns
    temp_cols = ["lagged_assets", "asset_growth_yoy", "depreciation", "lagged_net_income"]
    df = df.drop(columns=[c for c in temp_cols if c in df.columns], errors='ignore')
    
    return df







def load_fundamentals_from_new_schema(conn: sqlite3.Connection, 
                                       form_type_filter: Optional[str] = None,
                                       use_10q_only: bool = True) -> pd.DataFrame:
    """
    Load fundamentals from the new integrated schema (wide format).
    Directly reads from fundamentals table with all metric columns.
    Handles both EDGAR and framework-created schemas gracefully.
    
    Args:
        conn: SQLite connection
        form_type_filter: Optional filter - '10-Q' for quarterly only, '10-K' for annual only, None for all
        use_10q_only: If True (default), automatically set form_type_filter to '10-Q'
    """
    # Convert use_10q_only to form_type_filter
    if use_10q_only and form_type_filter is None:
        form_type_filter = '10-Q'
    # First, check what columns are available in the fundamentals table
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(fundamentals)")
    columns = {row[1] for row in cursor.fetchall()}
    
    # Build query with available columns
    base_cols = [
        "ticker",
        "fiscal_end_date as period_end_date",
        "as_of_date",
        "revenue",
        "net_income",
        "total_assets",
        "total_liabilities",
        "equity",
        "operating_cf",
        "free_cashflow",
        "current_assets",
        "current_liabilities",
        "capex",
        "shares_outstanding",
        "gross_profit",
        "operating_income",
        "ebitda",
        "debt",
        "cash",
    ]
    
    # Only include data_source if it exists
    if "data_source" in columns:
        base_cols.append("data_source")
    else:
        # Add a default value for backwards compatibility with EDGAR data
        base_cols.append("'edgar' as data_source")
    
    query = "SELECT " + ", ".join(base_cols) + " FROM fundamentals"
    
    # Add form_type filter if specified
    if form_type_filter is not None and "form_type" in columns:
        query += f" WHERE form_type = '{form_type_filter}'"
    
    df = pd.read_sql(query, conn)
    
    if df.empty:
        return df
    
    # Normalize date columns
    df["period_end_date"] = pd.to_datetime(df["period_end_date"])
    df["as_of_date"] = pd.to_datetime(df["as_of_date"])
    
    return df




def filter_fundamentals_to_10q(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter fundamentals to 10-Q (quarterly) filings only.
    Removes all 10-K (annual) filings to ensure consistent quarterly frequency.
    
    Args:
        df: DataFrame with 'form_type' column
    
    Returns:
        Filtered DataFrame containing only 10-Q filings
    """
    if "form_type" not in df.columns:
        print("Warning: form_type column not found. Returning data as-is.")
        return df
    
    initial_count = len(df)
    df_10q = df[df["form_type"] == "10-Q"].copy()
    final_count = len(df_10q)
    removed_count = initial_count - final_count
    
    if removed_count > 0:
        print(f"Filtered fundamentals to 10-Q only: {initial_count} -> {final_count} rows ({removed_count} 10-K filings removed)")
    
    return df_10q


def compute_rolling_volatility(prices: pd.DataFrame,
                               window_days: int = 126) -> pd.DataFrame:
    """
    Compute rolling volatility of daily log returns (stability feature).
    """
    df = prices.sort_values(["ticker", "trade_date"]).copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["log_ret"] = df.groupby("ticker")["adj_close"].transform(
        lambda s: np.log(s / s.shift(1))
    )

    df["volatility_6m"] = df.groupby("ticker")["log_ret"].transform(lambda x: x.rolling(window_days).std())
    return df[["ticker", "trade_date", "volatility_6m"]]


def load_companies_safely(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Load companies table, handling both EDGAR and framework schemas.
    EDGAR has: cik, ticker, company_name
    Framework has: ticker, cik, name, company_name, sector, industry, first_trade_date, last_trade_date, is_active
    """
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(companies)")
    columns = {row[1] for row in cursor.fetchall()}
    
    # Try to get sector and industry; default to None if not available
    try:
        if "sector" in columns and "industry" in columns:
            comp = pd.read_sql("SELECT ticker, sector, industry FROM companies", conn)
        else:
            # EDGAR schema: no sector/industry columns
            comp = pd.read_sql("SELECT ticker FROM companies", conn)
            comp["sector"] = "Unknown"
            comp["industry"] = "Unknown"
    except:
        # Fallback: just create empty dataframe with required structure
        comp = pd.DataFrame(columns=["ticker", "sector", "industry"])
    
    return comp


def fetch_10y_yield_series(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch 10-Year Treasury yield (^TNX) via yfinance.
    Returns DataFrame with columns [as_of_date, teny_yield] where yield is in decimal (e.g., 0.04).
    If retrieval fails, returns empty DataFrame so callers can fall back to NaN.
    """
    try:
        tnx = yf.download("^TNX", start=start_date, end=end_date, auto_adjust=False, progress=False)
        if tnx.empty:
            return pd.DataFrame()
        if isinstance(tnx.columns, pd.MultiIndex):
            tnx.columns = tnx.columns.get_level_values(0)
        tnx = tnx.reset_index()
        tnx.rename(columns={"Date": "as_of_date", "Adj Close": "adj_close"}, inplace=True)
        tnx["as_of_date"] = pd.to_datetime(tnx["as_of_date"])
        # ^TNX is quoted in yield * 100 (e.g., 4.00 => 4%). Convert to decimal.
        tnx["teny_yield"] = tnx["adj_close"] / 100.0
        return tnx[["as_of_date", "teny_yield"]]
    except Exception:
        return pd.DataFrame()


def compute_features(db_path: str = DB_PATH, use_10q_only: bool = True):
    """
    Compute engineered financial features and store them in SQLite.
    Features computed at each as-of date, based on latest known fundamentals from the new integrated schema.
    Plus rolling volatility from prices.
    
    Key features:
    - Reads from new unified fundamentals schema (yfinance + EDGAR merged)
    - Prefers yfinance data where available
    - Computes missing equity from accounting equation: equity = assets - liabilities
    - Only compute ratios when all required inputs are present (not NaN)
    - Growth metrics are only computed when valid sequential data exists
    - Can filter to 10-Q (quarterly) only to ensure consistent frequency
    
    Args:
        db_path: Path to SQLite database
        use_10q_only: If True, filter out 10-K (annual) filings to use only 10-Q (quarterly)
    """
    conn = sqlite3.connect(db_path)

    # 1) Load fundamentals from new integrated schema
    fund_wide = load_fundamentals_from_new_schema(conn, use_10q_only=use_10q_only)
    
    # 1.1) Filter to 10-Q only if requested (alternative method via filter function)
    if use_10q_only:
        fund_wide = filter_fundamentals_to_10q(fund_wide)
    
    if fund_wide.empty:
        print("No fundamentals available for feature computation.")
        conn.close()
        return

    # 1.1.5) TEMPORAL OUTLIER REMOVAL: Detect and remove statistical anomalies
    if DATA_QUALITY_AVAILABLE and clean_temporal_outliers is not None:
        print("\n[TEMPORAL OUTLIER REMOVAL]")
        # Ensure fiscal_end_date column exists (rename from period_end_date if needed)
        if "period_end_date" in fund_wide.columns and "fiscal_end_date" not in fund_wide.columns:
            fund_wide = fund_wide.rename(columns={"period_end_date": "fiscal_end_date"})
        
        fund_wide, outlier_report = clean_temporal_outliers(fund_wide, method='remove')
        if outlier_report.get('total_outliers_detected', 0) > 0:
            print(f"  Removed {outlier_report.get('rows_removed', 0)} rows with temporal outliers")
        
        # Restore period_end_date column name for consistency with rest of code
        if "fiscal_end_date" in fund_wide.columns and "period_end_date" not in fund_wide.columns:
            fund_wide = fund_wide.rename(columns={"fiscal_end_date": "period_end_date"})
    
    # 1.2) IMPUTATION: Compute missing equity from accounting equation
    # Where equity is missing but total_assets and total_liabilities exist, compute: equity = assets - liabilities
    if "equity" in fund_wide.columns and "total_assets" in fund_wide.columns and "total_liabilities" in fund_wide.columns:
        missing_equity = fund_wide["equity"].isna()
        has_assets_and_liab = fund_wide["total_assets"].notna() & fund_wide["total_liabilities"].notna()
        can_compute_equity = missing_equity & has_assets_and_liab
        
        fund_wide.loc[can_compute_equity, "equity"] = (
            fund_wide.loc[can_compute_equity, "total_assets"] - 
            fund_wide.loc[can_compute_equity, "total_liabilities"]
        )
        
        if can_compute_equity.sum() > 0:
            print(f"  Computed equity for {can_compute_equity.sum()} rows using: equity = assets - liabilities")

    # 1.5) FILTER: Keep only rows with valid financial data
    # We need at least revenue, net_income, total_assets, equity to compute meaningful features
    required_cols = ["revenue", "net_income", "total_assets", "equity"]
    has_all_required = fund_wide[required_cols].notna().all(axis=1)
    
    initial_count = len(fund_wide)
    fund_wide = fund_wide[has_all_required].copy()
    final_count = len(fund_wide)
    
    print(f"Filtered fundamentals: {initial_count} -> {final_count} rows (removed {initial_count - final_count} rows with missing core data)")
    
    if fund_wide.empty:
        print("No fundamentals with valid core financial data available for feature computation.")
        conn.close()
        return

    # 2) Join sector/industry from companies (handle both EDGAR and framework schemas)
    comp = load_companies_safely(conn)
    fund_wide = fund_wide.merge(comp, on="ticker", how="left")

    # 3) Compute rolling volatility from prices
    prices = pd.read_sql("SELECT ticker, trade_date, adj_close FROM prices", conn)
    vol_df = compute_rolling_volatility(prices)

    # 3.1) Prepare long-horizon price momentum inputs (12m) per ticker
    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    prices = prices.sort_values(["ticker", "trade_date"]).reset_index(drop=True)

    # 4) For each as-of snapshot, attach nearest volatility (same date)
    vol_df.rename(columns={"trade_date": "as_of_date"}, inplace=True)
    vol_df["as_of_date"] = pd.to_datetime(vol_df["as_of_date"])

    fund_wide["as_of_date"] = pd.to_datetime(fund_wide["as_of_date"])
    feat = pd.merge(
        fund_wide,
        vol_df,
        on=["ticker", "as_of_date"],
        how="left"
    )

    # Ensure numeric types for key financial fields before arithmetic ops
    numeric_cols = [
        "ebitda",
        "operating_income",
        "capex",
        "gross_profit",
    ]
    for col in numeric_cols:
        if col in feat.columns:
            feat[col] = pd.to_numeric(feat[col], errors="coerce")

    # 5) Compute fundamental ratios (raw, pre-standardization)
    # Avoid divide-by-zero with safe helper
    def safe_div(num, den):
        # Convert to numeric, coercing errors to NaN
        num = pd.to_numeric(num, errors='coerce')
        den = pd.to_numeric(den, errors='coerce')
        return np.where((den == 0) | np.isnan(den) | np.isnan(num), np.nan, num / den)

    # Profitability: net_income / revenue
    if "net_income" in feat.columns and "revenue" in feat.columns:
        feat["profit_margin"] = safe_div(feat["net_income"], feat["revenue"])
    else:
        feat["profit_margin"] = np.nan

    # Leverage: total_liabilities / total_assets
    # If total_liabilities not available, compute as (total_assets - equity) / total_assets
    # First try with total_liabilities if available, then fall back to computed liabilities
    if "total_liabilities" in feat.columns and "total_assets" in feat.columns:
        # Use total_liabilities where available
        feat["leverage_ratio"] = safe_div(feat["total_liabilities"], feat["total_assets"])
        
        # For rows with NaN (missing total_liabilities), try to compute from assets - equity
        missing_liab = feat["leverage_ratio"].isna()
        if missing_liab.any() and "equity" in feat.columns:
            has_both = feat.loc[missing_liab, "total_assets"].notna() & feat.loc[missing_liab, "equity"].notna()
            idx_missing = missing_liab.index[missing_liab]
            idx_can_compute = idx_missing[has_both.values]
            if len(idx_can_compute) > 0:
                total_liab = feat.loc[idx_can_compute, "total_assets"] - feat.loc[idx_can_compute, "equity"]
                feat.loc[idx_can_compute, "leverage_ratio"] = (total_liab / feat.loc[idx_can_compute, "total_assets"]).values
    elif "total_assets" in feat.columns and "equity" in feat.columns:
        # Approximate: liabilities = assets - equity
        total_liab = feat["total_assets"] - feat["equity"]
        feat["leverage_ratio"] = safe_div(total_liab, feat["total_assets"])
    else:
        feat["leverage_ratio"] = np.nan

    # Liquidity: current_assets / current_liabilities
    if "current_assets" in feat.columns and "current_liabilities" in feat.columns:
        feat["current_ratio"] = safe_div(feat["current_assets"], feat["current_liabilities"])
    else:
        feat["current_ratio"] = np.nan

    # Growth: revenue & assets growth vs previous quarter per ticker
    # IMPORTANT: Only compute where consecutive valid data exists (pct_change returns NaN 
    # where either current or previous value is NaN)
    feat = feat.sort_values(["ticker", "period_end_date"]).reset_index(drop=True)
    
    if "revenue" in feat.columns:
        # Only compute growth where consecutive non-NaN values exist
        feat["revenue_growth_yoy"] = feat.groupby("ticker")["revenue"].pct_change(periods=4)
    else:
        feat["revenue_growth_yoy"] = np.nan
        
    if "total_assets" in feat.columns:
        # Only compute growth where consecutive non-NaN values exist
        feat["asset_growth_yoy"] = feat.groupby("ticker", observed=True)["total_assets"].pct_change(periods=4)
    else:
        feat["asset_growth_yoy"] = np.nan

    # Investment: capex / assets
    if "capex" in feat.columns and "total_assets" in feat.columns:
        feat["capex_to_assets"] = safe_div(feat["capex"], feat["total_assets"])
    else:
        feat["capex_to_assets"] = np.nan

    # Valuation: earnings yield & book-to-price
    # Use price from 1 day BEFORE as_of_date to avoid look-ahead bias
    # (as_of_date represents when fundamentals became known; use historical price from before then)
    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    
    # Create a shifted version: for each as_of_date, find the most recent trading price from before that date
    feat["as_of_date_dt"] = pd.to_datetime(feat["as_of_date"])
    
    price_list = []
    for ticker in feat["ticker"].unique():
        feat_t = feat[feat["ticker"] == ticker].copy()
        prices_t = prices[prices["ticker"] == ticker].sort_values("trade_date").copy()
        
        # For each as_of_date in features, find the most recent price from BEFORE that date
        feat_t_prices = []
        
        if prices_t.empty:
            # If no price data for this ticker, create rows with NaN prices
            for idx, row in feat_t.iterrows():
                as_of = pd.to_datetime(row["as_of_date_dt"])
                row_data = {
                    "ticker": ticker,
                    "as_of_date_dt": as_of,
                    "adj_close": np.nan,
                    "price_12m_ago": np.nan,
                }
                feat_t_prices.append(row_data)
        else:
            prices_t_with_idx = prices_t.reset_index(drop=True).copy()
            
            for idx, row in feat_t.iterrows():
                as_of = pd.to_datetime(row["as_of_date_dt"])
                # Most recent price before as_of_date
                valid_prices = prices_t_with_idx[prices_t_with_idx["trade_date"] < as_of]
                if len(valid_prices) > 0:
                    price = valid_prices.iloc[-1]["adj_close"]
                else:
                    price = np.nan
                
                # Price approximately 12 months ago (252 trading days back)
                cutoff_date = as_of - pd.Timedelta(days=252)
                valid_12m = prices_t_with_idx[prices_t_with_idx["trade_date"] < cutoff_date]
                if len(valid_12m) > 0:
                    price_12m = valid_12m.iloc[-1]["adj_close"]
                else:
                    price_12m = np.nan
                
                row_data = {
                    "ticker": ticker,
                    "as_of_date_dt": as_of,
                    "adj_close": price,
                    "price_12m_ago": price_12m,
                }
                feat_t_prices.append(row_data)
        
        price_list.append(pd.DataFrame(feat_t_prices))
    
    # Create prices_lagged with proper columns even if price_list is empty
    if price_list:
        prices_lagged = pd.concat(price_list, ignore_index=True)
    else:
        prices_lagged = pd.DataFrame(columns=["ticker", "as_of_date_dt", "adj_close", "price_12m_ago"])
    
    # Merge lagged prices back to features
    feat = feat.merge(
        prices_lagged[["ticker", "as_of_date_dt", "adj_close", "price_12m_ago"]],
        on=["ticker", "as_of_date_dt"],
        how="left"
    )
    feat = feat.drop(columns=["as_of_date_dt"])
    
    # Earnings yield and book-to-price
    if "net_income" in feat.columns and "shares_outstanding" in feat.columns and "adj_close" in feat.columns:
        eps = safe_div(feat["net_income"], feat["shares_outstanding"])
        feat["earnings_yield"] = safe_div(eps, feat["adj_close"])
    else:
        feat["earnings_yield"] = np.nan
    
    if "equity" in feat.columns and "shares_outstanding" in feat.columns and "adj_close" in feat.columns:
        bvps = safe_div(feat["equity"], feat["shares_outstanding"])
        feat["book_to_price"] = safe_div(bvps, feat["adj_close"])
    else:
        feat["book_to_price"] = np.nan

    # Market cap, EV, solvency crossover
    feat["market_cap"] = safe_div(feat["adj_close"] * 1.0, 1.0)  # ensure numeric
    if "shares_outstanding" in feat.columns:
        feat["market_cap"] = feat["adj_close"] * feat["shares_outstanding"]
    else:
        feat["market_cap"] = np.nan
    feat["net_debt"] = np.nan
    if "debt" in feat.columns and "cash" in feat.columns:
        feat["net_debt"] = feat["debt"] - feat["cash"]
    elif "debt" in feat.columns:
        feat["net_debt"] = feat["debt"]

    feat["enterprise_value"] = feat["market_cap"]
    if "debt" in feat.columns:
        feat["enterprise_value"] = feat["enterprise_value"] + feat["debt"].fillna(0)
    if "cash" in feat.columns:
        feat["enterprise_value"] = feat["enterprise_value"] - feat["cash"].fillna(0)

    if "ebitda" in feat.columns:
        feat["ev_to_ebitda"] = safe_div(feat["enterprise_value"], feat["ebitda"])
        feat["net_debt_to_ebitda"] = safe_div(feat["net_debt"], feat["ebitda"])
    else:
        feat["ev_to_ebitda"] = np.nan
        feat["net_debt_to_ebitda"] = np.nan

    feat["valuation_x_solvency"] = feat["ev_to_ebitda"] * feat["net_debt_to_ebitda"]

    # Profitability and momentum crossover
    feat["roe"] = safe_div(feat.get("net_income"), feat.get("equity"))
    feat["momentum_12m"] = np.log(safe_div(feat["adj_close"], feat["price_12m_ago"]))
    feat["momentum_12m"].replace([np.inf, -np.inf], np.nan, inplace=True)
    feat["profitability_x_momentum"] = feat["roe"] * feat["momentum_12m"]

    # Normalize valuation ratios by 10Y yield
    min_date = pd.to_datetime(feat["as_of_date"].min())
    max_date = pd.to_datetime(feat["as_of_date"].max())
    ten_yield_df = fetch_10y_yield_series(
        start_date=(min_date - pd.Timedelta(days=365)).strftime("%Y-%m-%d"),
        end_date=(max_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    )
    if not ten_yield_df.empty:
        ten_yield_df = ten_yield_df.sort_values("as_of_date")
        feat = pd.merge_asof(
            feat.sort_values("as_of_date"),
            ten_yield_df,
            left_on="as_of_date",
            right_on="as_of_date",
            direction="backward",
        )
    else:
        feat["teny_yield"] = np.nan

    eps = safe_div(feat["net_income"], feat["shares_outstanding"]) if "shares_outstanding" in feat.columns else np.nan
    pe = safe_div(feat["adj_close"], eps)
    ps = safe_div(feat["market_cap"], feat["revenue"]) if "revenue" in feat.columns else np.nan
    feat["normalized_pe"] = pe * feat.get("teny_yield", np.nan)
    feat["normalized_ps"] = ps * feat.get("teny_yield", np.nan)

    # V-Score: volatility-adjusted valuation
    feat["v_score"] = safe_div(feat["ev_to_ebitda"], feat["volatility_6m"])

    # Price-implied growth gap (simplified reverse DCF proxy)
    # Cost of equity proxied as 10Y yield + 5% risk premium
    cost_equity = (feat.get("teny_yield", np.nan)).astype(float) + 0.05
    implied_growth = cost_equity - feat["earnings_yield"]

    # Historical 3y revenue CAGR (uses values ~12 quarters apart)
    feat = feat.sort_values(["ticker", "period_end_date"]).reset_index(drop=True)
    feat["revenue_12q_ago"] = feat.groupby("ticker", observed=True)["revenue"].shift(12)
    feat["hist_growth_3y"] = safe_div(feat["revenue"], feat["revenue_12q_ago"]) ** (1/3) - 1
    feat["price_implied_growth_gap"] = implied_growth - feat["hist_growth_3y"]

    # Accrual volatility ratio: std(Net Income - OCF) / std(Revenue) over trailing 4 quarters
    accrual_vol_list = []
    for ticker, grp in feat.groupby("ticker", sort=False):
        grp = grp.sort_values("period_end_date")
        accrual = grp["net_income"] - grp["operating_cf"]
        accrual_std = accrual.rolling(window=4, min_periods=3).std()
        rev_std = grp["revenue"].rolling(window=4, min_periods=3).std()
        ratio = safe_div(accrual_std, rev_std)
        accrual_vol_list.append(pd.DataFrame({
            "ticker": grp["ticker"],
            "period_end_date": grp["period_end_date"],
            "accrual_vol_ratio": ratio,
        }))
    if accrual_vol_list:
        accrual_df = pd.concat(accrual_vol_list, ignore_index=True)
        feat = feat.merge(accrual_df, on=["ticker", "period_end_date"], how="left")

    # Operating leverage snap: %Δ Operating Income / %Δ Revenue (QoQ)
    feat["op_income_chg"] = feat.groupby("ticker", observed=True)["operating_income"].pct_change()
    feat["revenue_chg"] = feat.groupby("ticker", observed=True)["revenue"].pct_change()
    feat["operating_leverage_snap"] = safe_div(feat["op_income_chg"], feat["revenue_chg"])

    # Capex-to-depreciation gap (depr approximated as EBITDA - Operating Income)
    if "ebitda" in feat.columns and "operating_income" in feat.columns:
        feat["depreciation_proxy"] = feat["ebitda"] - feat["operating_income"]
    else:
        feat["depreciation_proxy"] = np.nan
    feat["capex_to_depr_gap"] = safe_div(feat["capex"], feat["depreciation_proxy"])

    # Revenue vs Accounts Receivable growth gap (AR unavailable -> NaN placeholder)
    feat["rev_ar_growth_gap"] = np.nan

    # Piotroski F-Score (best-effort with available fields)
    feat["roa"] = safe_div(feat.get("net_income"), feat.get("total_assets"))
    feat = feat.sort_values(["ticker", "period_end_date"]).reset_index(drop=True)

    piotroski_scores = []
    for ticker, grp in feat.groupby("ticker", sort=False):
        grp = grp.copy()
        grp["roa_prev"] = grp["roa"].shift(1)
        grp["cfo"] = safe_div(grp.get("operating_cf"), grp.get("total_assets"))
        grp["leverage_prev"] = grp["leverage_ratio"].shift(1)
        grp["current_ratio_prev"] = grp["current_ratio"].shift(1)
        grp["shares_prev"] = grp.get("shares_outstanding").shift(1) if "shares_outstanding" in grp.columns else np.nan
        grp["gross_margin"] = safe_div(grp.get("gross_profit"), grp.get("revenue"))
        grp["gross_margin_prev"] = grp["gross_margin"].shift(1)
        grp["asset_turnover"] = safe_div(grp.get("revenue"), grp.get("total_assets"))
        grp["asset_turnover_prev"] = grp["asset_turnover"].shift(1)

        components = pd.DataFrame(index=grp.index)
        components["f1_roa"] = (grp["roa"] > 0).astype(float)
        components["f2_cfo"] = (grp["cfo"] > 0).astype(float)
        components["f3_d_roa"] = (grp["roa"] > grp["roa_prev"]).astype(float)
        components["f4_accrual"] = (grp.get("operating_cf") > grp.get("net_income")).astype(float)
        components["f5_leverage"] = (grp["leverage_ratio"] < grp["leverage_prev"]).astype(float)
        components["f6_liquidity"] = (grp["current_ratio"] > grp["current_ratio_prev"]).astype(float)
        components["f7_shares"] = (grp["shares_outstanding"] <= grp["shares_prev"]).astype(float) if "shares_outstanding" in grp.columns else np.nan
        components["f8_margin"] = (grp["gross_margin"] > grp["gross_margin_prev"]).astype(float)
        components["f9_turnover"] = (grp["asset_turnover"] > grp["asset_turnover_prev"]).astype(float)

        score = components.sum(axis=1, min_count=1)
        score[components.isna().all(axis=1)] = np.nan
        grp["piotroski_f"] = score
        piotroski_scores.append(grp[["ticker", "period_end_date", "piotroski_f"]])

    if piotroski_scores:
        piotroski_df = pd.concat(piotroski_scores, ignore_index=True)
        feat = feat.merge(piotroski_df, on=["ticker", "period_end_date"], how="left", suffixes=("", "_piot_tmp"))

    # Altman Z-Score (public company variant with available proxies)
    wc = feat.get("current_assets") - feat.get("current_liabilities")
    re_proxy = feat.get("equity")  # proxy due to missing retained earnings
    ebit = feat.get("operating_income")
    ebit = np.where(np.isnan(ebit) & feat.get("ebitda").notna(), feat.get("ebitda"), ebit)
    mve = feat.get("market_cap")
    tl = feat.get("total_liabilities")
    ta = feat.get("total_assets")
    sales = feat.get("revenue")
    z_score = (
        1.2 * safe_div(wc, ta) +
        1.4 * safe_div(re_proxy, ta) +
        3.3 * safe_div(ebit, ta) +
        0.6 * safe_div(mve, tl) +
        1.0 * safe_div(sales, ta)
    )
    feat["altman_z"] = z_score

    # Beneish M-Score (best-effort; many components may be missing -> NaN)
    beneish_list = []
    for ticker, grp in feat.groupby("ticker", sort=False):
        grp = grp.copy()
        grp["revenue_prev"] = grp["revenue"].shift(1)
        grp["gross_profit_prev"] = grp["gross_profit"].shift(1)
        grp["total_assets_prev"] = grp["total_assets"].shift(1)
        grp["cogs"] = grp["revenue"] - grp["gross_profit"]
        grp["cogs_prev"] = grp["cogs"].shift(1)

        # Components (approximated where data exist)
        cash_series = grp["cash"] if "cash" in grp.columns else 0
        gmi = safe_div(grp["gross_profit_prev"] / grp["revenue_prev"], grp["gross_profit"] / grp["revenue"])
        aqi = safe_div(
            (grp["total_assets"] - grp["cogs"] - cash_series) / grp["total_assets"],
            (grp["total_assets_prev"] - grp["cogs_prev"] - (cash_series.shift(1) if isinstance(cash_series, pd.Series) else cash_series)) / grp["total_assets_prev"]
        )
        sgi = safe_div(grp["revenue"], grp["revenue_prev"])
        lvgi = safe_div(grp["total_liabilities"] / grp["total_assets"], grp["total_liabilities"].shift(1) / grp["total_assets_prev"])
        tata = safe_div((grp["net_income"] - grp["operating_cf"]), grp["total_assets"])

        # Simplified M-score using available components; set NaN if key parts missing
        m_core = (
            -4.84 +
            0.528 * gmi +
            0.404 * aqi +
            0.892 * sgi +
            4.679 * tata -
            0.327 * lvgi
        )
        missing_components = (
            pd.isna(gmi) | pd.isna(aqi) | pd.isna(sgi) | pd.isna(tata) | pd.isna(lvgi)
        )
        m_core[missing_components] = np.nan
        grp["beneish_m"] = m_core
        beneish_list.append(grp[["ticker", "period_end_date", "beneish_m"]])

    if beneish_list:
        beneish_df = pd.concat(beneish_list, ignore_index=True)
        feat = feat.merge(beneish_df, on=["ticker", "period_end_date"], how="left", suffixes=("", "_beneish_tmp"))

    # 6) Winsorize and standardize within sector at each as-of date
    raw_cols = [
        "profit_margin", "leverage_ratio", "current_ratio",
        "revenue_growth_yoy", "asset_growth_yoy", "capex_to_assets",
        "earnings_yield", "book_to_price", "volatility_6m"
    ]

    # Ensure sector column exists; if not, fill with 'Unknown'
    if "sector" not in feat.columns:
        feat["sector"] = "Unknown"
    feat["sector"] = feat["sector"].fillna("Unknown")
    
    # Ensure industry column exists; if not, fill with 'Unknown'
    if "industry" not in feat.columns:
        feat["industry"] = "Unknown"
    feat["industry"] = feat["industry"].fillna("Unknown")

    feat = winsorize_and_standardize(feat, raw_cols, group_cols=["as_of_date", "sector"])

    # 7) Keep only the columns we need
    out_cols = [
        "ticker", "as_of_date", "sector", "industry",
        "profit_margin", "leverage_ratio", "current_ratio",
        "revenue_growth_yoy", "asset_growth_yoy", "capex_to_assets",
        "earnings_yield", "book_to_price", "volatility_6m",
        "ev_to_ebitda", "net_debt_to_ebitda", "valuation_x_solvency",
        "roe", "momentum_12m", "profitability_x_momentum",
        "piotroski_f", "altman_z", "beneish_m",
        "normalized_pe", "normalized_ps",
        "v_score", "price_implied_growth_gap", "accrual_vol_ratio",
        "operating_leverage_snap", "capex_to_depr_gap", "rev_ar_growth_gap",
        "z_profit_margin", "z_leverage_ratio", "z_current_ratio",
        "z_revenue_growth_yoy", "z_asset_growth_yoy", "z_capex_to_assets",
        "z_earnings_yield", "z_book_to_price", "z_volatility_6m"
    ]
    
    # Only keep columns that exist
    out_cols = [c for c in out_cols if c in feat.columns]

    feat = feat[out_cols].copy()
    
    # 8) Keep only quarterly snapshots (no forward-fill to daily dates)
    # Each ticker-date combination represents a quarterly feature snapshot
    # at period_end_date + lag_days
    feat["as_of_date"] = pd.to_datetime(feat["as_of_date"])
    
    feat.to_sql("features", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    print("Features computed and stored.")


def compute_features_enhanced(db_path: str = DB_PATH, use_10q_only: bool = True):
    """
    Enhanced feature computation including:
    1. Earnings quality metrics (accruals, cash flow quality, etc.)
    2. Market trend features (SPX returns, volatility, momentum)
    3. Industry-level predictions and relative outperformance measures
    
    Features stored in features_enhanced table with ~50+ total columns including:
    - Original fundamental features and their z-scores
    - 10 earnings quality metrics and their z-scores
    - Market trend features from S&P 500
    - Industry prediction features and relative metrics
    
    Args:
        db_path: Path to SQLite database
        use_10q_only: If True, filter out 10-K (annual) filings to use only 10-Q (quarterly)
    """
    conn = sqlite3.connect(db_path)
    
    # Step 0.5: FUNDAMENTALS GAP OPTIMIZATION - Fill missing data gaps intelligently
    if DATA_QUALITY_AVAILABLE and apply_all_imputation is not None:
        print("\n[FUNDAMENTALS GAP OPTIMIZATION]")
        fund = pd.read_sql("SELECT * FROM fundamentals", conn)
        
        if not fund.empty:
            # Baseline: count missing data
            baseline_nulls = fund.isnull().sum()
            
            # Apply all imputation strategies
            fund_imputed = apply_all_imputation(fund, verbose=True)
            
            # Calculate improvements
            after_nulls = fund_imputed.isnull().sum()
            improvement_cols = baseline_nulls[baseline_nulls > 0].index
            
            print(f"\n  Gap Optimization Results:")
            for col in improvement_cols:
                if baseline_nulls[col] > 0:
                    filled = baseline_nulls[col] - after_nulls[col]
                    pct = (filled / baseline_nulls[col] * 100) if baseline_nulls[col] > 0 else 0
                    if filled > 0:
                        print(f"    {col}: {filled} gaps filled (+{pct:.1f}%)")
            
            # Save optimized fundamentals
            fund_imputed.to_sql("fundamentals", conn, if_exists="replace", index=False)
            conn.commit()
            print(f"  Optimized fundamentals saved")
    
    # Step 1: Compute basic features (if not already done)
    print("\n[Enhanced Features] Computing base features...")
    compute_features(db_path, use_10q_only=use_10q_only)
    
    # Step 2: Compute market trends
    print("[Enhanced Features] Computing market trends...")
    market_trends_df = pd.DataFrame()  # Skipped for fundamental-only configuration
    print("  Skipped: fundamental-only feature set (no market trend features).")
    
    # Step 3: Compute industry predictions
    print("[Enhanced Features] Computing industry predictions...")
    industry_pred_df = pd.DataFrame()  # Skipped for fundamental-only configuration
    print("  Skipped: fundamental-only feature set (no industry prediction features).")
    
    # Step 4: Load base features and fundamentals
    print("[Enhanced Features] Loading base features and fundamentals...")
    feat = pd.read_sql("SELECT * FROM features", conn)
    fund = load_fundamentals_from_new_schema(conn, use_10q_only=use_10q_only)
    
    if feat.empty:
        print("No base features available.")
        conn.close()
        return
    
    # Step 5: Compute earnings quality metrics
    print("[Enhanced Features] Computing earnings quality metrics...")
    fund_with_quality = compute_earnings_quality_metrics(fund)
    
    # Merge quality metrics into features
    quality_cols = [
        "ticker", "as_of_date",
        "accruals_ratio", "cash_flow_quality", "earnings_persistence",
        "cash_earnings_ratio", "operating_leverage", "cash_conversion_efficiency",
        "revenue_quality", "ebitda_to_net_income", "free_cash_flow_to_net_income",
        "depreciation_to_assets"
    ]
    
    quality_metrics = fund_with_quality[[c for c in quality_cols if c in fund_with_quality.columns]].copy()
    quality_metrics["as_of_date"] = pd.to_datetime(quality_metrics["as_of_date"])
    
    feat["as_of_date"] = pd.to_datetime(feat["as_of_date"])
    feat = feat.merge(quality_metrics, on=["ticker", "as_of_date"], how="left")
    
    # Step 6: Attach market trends
    print("[Enhanced Features] Attaching market trends...")
    if not market_trends_df.empty:
        market_trends_df["trade_date"] = pd.to_datetime(market_trends_df["trade_date"])
        
        # For each feature date, get the most recent market trend data from before that date
        feat_market = []
        for ticker in feat["ticker"].unique():
            feat_t = feat[feat["ticker"] == ticker].copy()
            feat_t = feat_t.sort_values("as_of_date").reset_index(drop=True)
            
            # Use merge_asof to get most recent market data before each feature date
            market_sorted = market_trends_df.sort_values("trade_date")
            feat_t_sorted = feat_t.sort_values("as_of_date")
            
            merged = pd.merge_asof(
                feat_t_sorted,
                market_sorted,
                left_on="as_of_date",
                right_on="trade_date",
                direction="backward"
            )
            
            feat_market.append(merged)
        
        feat = pd.concat(feat_market, ignore_index=True)
        
        # Rename market trend columns to avoid conflicts
        market_cols = [c for c in market_trends_df.columns if c != "trade_date"]
        for col in market_cols:
            if col in feat.columns and col not in ["ticker", "as_of_date", "sector", "industry"]:
                feat[f"market_trend_{col}"] = feat[col]
                feat = feat.drop(columns=[col], errors='ignore')
    
    # Step 7: Attach industry predictions
    print("[Enhanced Features] Attaching industry predictions...")
    if not industry_pred_df.empty:
        industry_pred_df["trade_date"] = pd.to_datetime(industry_pred_df["trade_date"])
        
        # Merge industry predictions by industry and date (forward-fill)
        feat_industry = []
        for ticker in feat["ticker"].unique():
            feat_t = feat[feat["ticker"] == ticker].copy()
            
            if "industry" in feat_t.columns and not feat_t["industry"].isna().all():
                industry = feat_t["industry"].iloc[0]
                
                # Get industry predictions for this ticker's industry
                ind_pred = industry_pred_df[industry_pred_df["industry"] == industry].copy()
                
                if not ind_pred.empty:
                    ind_pred_sorted = ind_pred.sort_values("trade_date")
                    feat_t_sorted = feat_t.sort_values("as_of_date")
                    
                    merged = pd.merge_asof(
                        feat_t_sorted,
                        ind_pred_sorted,
                        left_on="as_of_date",
                        right_on="trade_date",
                        direction="backward"
                    )
                    
                    feat_industry.append(merged)
                else:
                    feat_industry.append(feat_t)
            else:
                feat_industry.append(feat_t)
        
        if feat_industry:
            feat = pd.concat(feat_industry, ignore_index=True)
    
    # Step 8: Compute relative-to-industry outperformance metrics
    print("[Enhanced Features] Computing relative-to-industry metrics...")
    
    # If industry predictions are available, compute relative metrics
    if "industry_pred_profit_margin_median" in feat.columns and "profit_margin" in feat.columns:
        feat["rel_to_industry_profit_margin"] = (
            feat["profit_margin"] - feat["industry_pred_profit_margin_median"]
        )
    else:
        feat["rel_to_industry_profit_margin"] = np.nan
    
    if "industry_pred_leverage_median" in feat.columns and "leverage_ratio" in feat.columns:
        feat["rel_to_industry_leverage"] = (
            feat["leverage_ratio"] - feat["industry_pred_leverage_median"]
        )
    else:
        feat["rel_to_industry_leverage"] = np.nan
    
    if "industry_pred_earnings_yield_median" in feat.columns and "earnings_yield" in feat.columns:
        feat["rel_to_industry_earnings_yield"] = (
            feat["earnings_yield"] - feat["industry_pred_earnings_yield_median"]
        )
    else:
        feat["rel_to_industry_earnings_yield"] = np.nan
    
    # Step 9: Standardize all new metrics by sector and date
    print("[Enhanced Features] Standardizing earnings quality and relative metrics...")
    
    # Define earnings quality metrics to standardize
    eq_raw_cols = [
        "accruals_ratio", "cash_flow_quality", "earnings_persistence",
        "cash_earnings_ratio", "operating_leverage", "cash_conversion_efficiency",
        "revenue_quality", "ebitda_to_net_income", "free_cash_flow_to_net_income",
        "depreciation_to_assets"
    ]
    
    eq_raw_cols = [c for c in eq_raw_cols if c in feat.columns]
    
    if eq_raw_cols and "sector" in feat.columns and "as_of_date" in feat.columns:
        feat["sector"] = feat["sector"].fillna("Unknown")
        feat = winsorize_and_standardize(feat, eq_raw_cols, group_cols=["as_of_date", "sector"])
    
    # Step 10: Select final columns for enhanced features table
    print("[Enhanced Features] Finalizing feature set...")
    
    final_cols = [
        "ticker", "as_of_date", "sector", "industry",
        # Original raw features
        "profit_margin", "leverage_ratio", "current_ratio",
        "revenue_growth_yoy", "asset_growth_yoy", "capex_to_assets",
        "earnings_yield", "book_to_price", "volatility_6m",
        "ev_to_ebitda", "net_debt_to_ebitda", "valuation_x_solvency",
        "roe", "momentum_12m", "profitability_x_momentum",
        "piotroski_f", "altman_z", "beneish_m",
        "normalized_pe", "normalized_ps",
        "v_score", "price_implied_growth_gap", "accrual_vol_ratio",
        "operating_leverage_snap", "capex_to_depr_gap", "rev_ar_growth_gap",
        # Original standardized features
        "z_profit_margin", "z_leverage_ratio", "z_current_ratio",
        "z_revenue_growth_yoy", "z_asset_growth_yoy", "z_capex_to_assets",
        "z_earnings_yield", "z_book_to_price", "z_volatility_6m",
        # Earnings quality metrics
        "accruals_ratio", "cash_flow_quality", "earnings_persistence",
        "cash_earnings_ratio", "operating_leverage", "cash_conversion_efficiency",
        "revenue_quality", "ebitda_to_net_income", "free_cash_flow_to_net_income",
        "depreciation_to_assets",
        # Earnings quality standardized
        "z_accruals_ratio", "z_cash_flow_quality", "z_earnings_persistence",
        "z_cash_earnings_ratio", "z_operating_leverage", "z_cash_conversion_efficiency",
        "z_revenue_quality", "z_ebitda_to_net_income", "z_free_cash_flow_to_net_income",
        "z_depreciation_to_assets",
    ]
    
    # Keep only columns that exist
    final_cols = [c for c in final_cols if c in feat.columns]
    feat_enhanced = feat[final_cols].copy()
    
    # Drop any rows with all NaN features (keep at least some data)
    feature_cols_only = [c for c in final_cols if c not in ["ticker", "as_of_date", "sector", "industry"]]
    feat_enhanced = feat_enhanced[feat_enhanced[feature_cols_only].notna().any(axis=1)]
    
    # Store enhanced features
    feat_enhanced.to_sql("features_enhanced", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    
    print(f"[Enhanced Features] Computed and stored {len(feat_enhanced)} enhanced feature records.")
    print(f"[Enhanced Features] Total columns: {len(final_cols)}")
    print(f"[Enhanced Features] Components: fundamental + earnings quality")



def winsorize_series(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Winsorize a series at given quantiles."""
    q_low = s.quantile(lower)
    q_high = s.quantile(upper)
    return s.clip(lower=q_low, upper=q_high)


def winsorize_and_standardize(df: pd.DataFrame,
                              cols: List[str],
                              group_cols: List[str]) -> pd.DataFrame:
    """
    Winsorize and z-score features within groups (e.g. by sector and date).
    """
    df = df.copy()
    
    # Create a new dataframe to collect results
    result_list = []
    
    # Group and apply transformation
    for group_keys, group in df.groupby(group_cols, sort=False):
        group = group.copy()
        
        for c in cols:
            if c not in group.columns:
                continue
            s = group[c]
            w = winsorize_series(s)
            mean = w.mean()
            std = w.std(ddof=0)
            z = (w - mean) / std if std > 0 else np.nan
            group[c] = w
            group[f"z_{c}"] = z
        
        result_list.append(group)
    
    # Concatenate all group results
    if result_list:
        result = pd.concat(result_list, ignore_index=True)
    else:
        result = df
    
    # Ensure clean index (no MultiIndex)
    result = result.reset_index(drop=True)
    
    return result


# ---------------------- MODELING & BACKTESTING ------------------------------ #

@dataclass
class ModelSpec:
    name: str
    estimator: object
    param_grid: Dict


def prepare_features_for_modeling(X: np.ndarray, feature_cols: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Prepare features for modeling by:
    1. Removing features with all NaN values
    2. Imputing remaining features with column mean
    
    Returns:
        Tuple of (imputed_X, valid_feature_cols)
    """
    from sklearn.impute import SimpleImputer
    
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(X, columns=feature_cols)
    
    # Find features with at least one non-NaN value
    valid_cols = df.columns[df.notna().any()].tolist()
    
    if not valid_cols:
        raise ValueError("No valid features with non-NaN values available")
    
    # Keep only valid features
    X_valid = df[valid_cols].values
    
    # Impute NaN values in remaining features with column means
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X_valid)
    
    return X_imputed, valid_cols


def compute_optimal_pca_components(X: np.ndarray, 
                                  variance_threshold: float = 0.9,
                                  max_components: Optional[int] = None) -> Tuple[int, float, List[float]]:
    """
    Determine optimal number of PCA components to retain desired variance.
    
    Uses incremental PCA fitting to find minimum components explaining
    at least variance_threshold (default 90%) of total variance.
    
    Args:
        X: Feature matrix (n_samples × n_features)
        variance_threshold: Target explained variance ratio (0.9 = 90%)
        max_components: Maximum components to consider (default: min(n_samples, n_features))
    
    Returns:
        Tuple of (optimal_n_components, total_explained_variance, cumsum_explained_variance_ratios)
    """
    
    n_samples, n_features = X.shape
    
    # Cannot have more components than features or samples
    if max_components is None:
        max_components = min(n_samples, n_features)
    else:
        max_components = min(max_components, min(n_samples, n_features))
    
    # Need at least 1 component
    max_components = max(1, max_components)
    
    # PCA maximizes variance, so variables with large scales will dominate 
    # the components. We must standardize features (mean=0, std=1) first.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit PCA with all possible components on SCALED data
    pca = PCA(n_components=min(max_components, n_features))
    pca.fit(X_scaled)
    
    # Get cumulative explained variance
    explained_var_ratio = pca.explained_variance_ratio_
    cumsum_var = np.cumsum(explained_var_ratio)
    
    # Find minimum components to reach threshold
    n_components_needed = np.argmax(cumsum_var >= variance_threshold) + 1
    n_components_needed = min(n_components_needed, len(cumsum_var))
    
    # If no components reach threshold, use all
    if n_components_needed == 0 or cumsum_var[n_components_needed - 1] < variance_threshold:
        n_components_needed = len(cumsum_var)
    
    total_variance_explained = cumsum_var[n_components_needed - 1]
    
    return n_components_needed, total_variance_explained, cumsum_var.tolist()

def make_model_specs(use_pca: bool = False,
                     n_components: int = 5,
                     n_features: int = None,
                     n_samples: int = None,
                     X_for_pca: Optional[np.ndarray] = None,
                     variance_threshold: float = 0.9) -> List[ModelSpec]:
    """
    Define model specs with hyperparameter grids. If use_pca is True,
    wrap models in a PCA pipeline with variance-aware component selection.
    
    IMPROVED PCA LOGIC:
    - If X_for_pca is provided: analyzes actual data to find components for variance_threshold (90%)
    - If X_for_pca is None: uses adaptive estimation based on n_samples and n_features
    - Includes diagnostic output showing variance explained by selected components
    
    For very small datasets (n_samples < 100), use only simple models.
    
    Args:
        use_pca: Whether to apply PCA
        n_components: Default fallback n_components (only used if X_for_pca not provided)
        n_features: Number of features (used for adaptive estimation)
        n_samples: Number of samples (used for adaptive estimation)
        X_for_pca: Actual feature matrix to analyze for optimal components (recommended)
        variance_threshold: Target explained variance (default 0.9 = 90%)
    """
    # Start with all models
    all_models = [
        ModelSpec(
            name="linear",
            estimator=LinearRegression(),
            param_grid={}
        ),
        ModelSpec(
            name="ridge",
            estimator=Ridge(random_state=RANDOM_STATE, solver="auto"),
            param_grid={"alpha": [0.1, 1.0, 10.0]}
        ),
        ModelSpec(
            name="lasso",
            estimator=Lasso(random_state=RANDOM_STATE, max_iter=1000, tol=1e-2, warm_start=True),
            param_grid={"alpha": [0.01, 0.1, 1.0]}
        ),
        ModelSpec(
            name="rf",
            estimator=RandomForestRegressor(random_state=RANDOM_STATE, n_estimators=100, n_jobs=1),
            param_grid={"max_depth": [5, 7], "max_features": ["sqrt"]}
        ),
        ModelSpec(
            name="mlp",
            estimator=MLPRegressor(
                hidden_layer_sizes=(32,8),
                activation="relu",
                random_state=RANDOM_STATE,
                max_iter=200,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10
            ),
            param_grid={"alpha": [0.001]}
        ),
        ModelSpec(
            name="hist_gbm", # Handles NaNs natively (no imputer needed)
            estimator=HistGradientBoostingRegressor(
                random_state=RANDOM_STATE, 
                max_iter=200, 
                early_stopping=True,
                validation_fraction=0.1
            ),
            param_grid={
                "learning_rate": [0.01, 0.1], 
                "max_depth": [3, 5],
                "l2_regularization": [0.0, 1.0]
            }
        )
    ]
    
    # Filter models for very small datasets
    if n_samples is not None and n_samples < 100:
        print(f"\n[DEBUG] Very small dataset (n_samples={n_samples}), using only simple models")
        base_models = [m for m in all_models if m.name in ["linear", "ridge", "lasso"]]
    else:
        base_models = all_models

    specs = []
    
    # Determine optimal PCA components
    pca_n_components = n_components
    pca_variance_explained = None
    
    if use_pca and n_samples is not None and n_samples >= 50:
        if X_for_pca is not None:
            # Analyze actual data for optimal components
            try:
                optimal_comps, var_explained, cumsum_vars = compute_optimal_pca_components(
                    X_for_pca, 
                    variance_threshold=variance_threshold,
                    max_components=min(20, X_for_pca.shape[1])  # Cap at 20 components
                )
                pca_n_components = optimal_comps
                pca_variance_explained = var_explained
                
                print(f"\n[PCA Analysis]")
                print(f"  Data shape: {X_for_pca.shape[0]} samples × {X_for_pca.shape[1]} features")
                print(f"  Target variance: {variance_threshold*100:.0f}%")
                print(f"  Optimal components: {pca_n_components}")
                print(f"  Variance explained: {var_explained*100:.1f}%")
                print(f"  Variance by component: {[f'{v*100:.1f}%' for v in cumsum_vars[:min(10, len(cumsum_vars))]]}")
                
            except Exception as e:
                print(f"\n[WARNING] PCA analysis failed: {e}, using adaptive estimation")
                # Fall back to adaptive estimation
                if n_features is not None and n_samples is not None:
                    max_components = min(n_samples, n_features)
                    pca_n_components = min(n_components, max(1, max_components - 1))
        else:
            # Adaptive estimation when actual data not available
            if n_features is not None and n_samples is not None:
                max_components = min(n_samples, n_features)
                pca_n_components = min(n_components, max(1, max_components - 1))
                print(f"\n[PCA Config] Using adaptive components: {pca_n_components}")
                print(f"  (n_samples={n_samples}, n_features={n_features}, max_possible={max_components})")
    
    for ms in base_models:
        if use_pca and n_samples is not None and n_samples >= 50:
            # Use PCA pipeline with computed optimal components
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=pca_n_components, random_state=RANDOM_STATE)),
                ("model", ms.estimator),
            ])
            pg = {f"model__{k}": v for k, v in ms.param_grid.items()}
            name = ms.name + "_pca"
            specs.append(ModelSpec(name=name, estimator=pipe, param_grid=pg))
        else:
            # No PCA: either use_pca=False or dataset too small
            specs.append(ms)
    
    return specs


def compute_feature_importance_for_model(model: object,
                                         X_ref: np.ndarray,
                                         y_ref: np.ndarray,
                                         feature_names: List[str],
                                         n_repeats: int = 5) -> pd.DataFrame:
    """
    Compute normalized feature importances for a fitted model.
    
    Preference order:
      1) Absolute value of coefficients (linear models without PCA)
      2) Built-in feature_importances_ (tree ensembles)
      3) Permutation importance (fallback and for PCA pipelines)
    
    Returns a DataFrame with columns:
      - feature: name of the input feature
      - importance: normalized weight (sums to 1 within a fold/model)
      - importance_raw: raw, unnormalized importance value
      - importance_method: which method was used
    """
    if X_ref is None or X_ref.size == 0 or not feature_names:
        return pd.DataFrame()
    
    base_model = model
    has_pca = False
    if hasattr(model, "named_steps"):
        base_model = model.named_steps.get("model", model)
        has_pca = "pca" in model.named_steps
    
    importance_values = None
    method = None
    
    try:
        # Prefer coefficient-based importance when we can map directly to features
        if not has_pca and hasattr(base_model, "coef_"):
            coefs = getattr(base_model, "coef_", None)
            if coefs is not None:
                importance_values = np.abs(np.ravel(coefs))
                method = "abs_coef"
        
        # Tree-based models expose feature_importances_
        if importance_values is None and (not has_pca) and hasattr(base_model, "feature_importances_"):
            importance_values = np.abs(np.array(base_model.feature_importances_))
            method = "model_attr"
        
        # General fallback: permutation importance (works with pipelines/PCA)
        if importance_values is None:
            perm = permutation_importance(
                model,
                X_ref,
                y_ref,
                n_repeats=n_repeats,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
            importance_values = np.abs(perm.importances_mean)
            method = "permutation"
    
    except Exception:
        # Last-resort fallback to permutation importance
        try:
            perm = permutation_importance(
                model,
                X_ref,
                y_ref,
                n_repeats=max(3, n_repeats // 2),
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
            importance_values = np.abs(perm.importances_mean)
            method = "permutation_fallback"
        except Exception:
            return pd.DataFrame()
    
    if importance_values is None or len(importance_values) == 0:
        return pd.DataFrame()
    
    importance_values = np.nan_to_num(importance_values, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Align lengths defensively
    n_features_used = min(len(feature_names), len(importance_values))
    importance_values = importance_values[:n_features_used]
    feature_names = feature_names[:n_features_used]
    
    total = float(np.sum(importance_values))
    if total == 0.0:
        return pd.DataFrame()
    
    normalized = importance_values / total
    
    return pd.DataFrame({
        "feature": feature_names,
        "importance": normalized,
        "importance_raw": importance_values,
        "importance_method": method
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def load_modeling_data(db_path: str,
                       horizon_key: str,
                       use_standardized: bool = True,
                       sector_filter: Optional[str] = None,
                       use_10q_only: bool = True) -> pd.DataFrame:
    """
    Build modeling dataset by joining features + labels.
    horizon_key: one of '6m', '12m', etc.
    
    IMPORTANT: Features are quarterly snapshots. Labels are computed at EACH feature date
    (quarterly as_of_date), not at every trading date. This ensures we have ~140 rows
    (quarterly data) not ~2000+ rows (daily data).
    
    Strategy: For each ticker, keep only label rows where the as_of_date matches a feature date.
    
    Args:
        db_path: Path to SQLite database
        horizon_key: One of '6m', '12m', '18m', '24m', '36m'
        use_standardized: Whether to use z-scored features
        sector_filter: Optional filter to single sector
        use_10q_only: If True, filter out 10-K filings (quarterly only)
    """
    conn = sqlite3.connect(db_path)
    
    # Try to load features_full (with macro); fall back to features if not available
    try:
        feat = pd.read_sql("SELECT * FROM features_full", conn)
    except Exception as e:
        print(f"Note: features_full not available: {e}")
        try:
            feat = pd.read_sql("SELECT * FROM features", conn)
        except Exception as e2:
            print(f"ERROR: Could not load features: {e2}")
            conn.close()
            return pd.DataFrame()
    
    try:
        labels = pd.read_sql("SELECT * FROM labels", conn)
    except Exception as e:
        print(f"ERROR: Could not load labels table: {e}")
        conn.close()
        return pd.DataFrame()
    
    conn.close()
    
    if feat.empty:
        print("ERROR: Features table is empty")
        return pd.DataFrame()
    
    if labels.empty:
        print("ERROR: Labels table is empty")
        return pd.DataFrame()
    
    # Prefer alpha labels; fall back to raw log returns if alpha not available
    label_col = f"alpha_{horizon_key}"
    if label_col not in labels.columns:
        fallback_label = f"logret_{horizon_key}"
        if fallback_label in labels.columns:
            label_col = fallback_label
            print(f"Note: Alpha label '{f'alpha_{horizon_key}'}' missing; using '{label_col}' instead.")
        else:
            print(f"ERROR: Label column '{label_col}' not found in labels table")
            print(f"Available columns: {list(labels.columns)}")
            return pd.DataFrame()

    feat["as_of_date"] = pd.to_datetime(feat["as_of_date"])
    labels["as_of_date"] = pd.to_datetime(labels["as_of_date"])

    # For each ticker separately, keep only label dates that match feature dates
    # This ensures we use quarterly data, not daily data
    result_list = []
    for ticker in feat["ticker"].unique():
        feat_t = feat[feat["ticker"] == ticker].sort_values("as_of_date").reset_index(drop=True)
        labels_t = labels[labels["ticker"] == ticker].sort_values("as_of_date").reset_index(drop=True)
        
        if feat_t.empty or labels_t.empty:
            continue
        
        # Get the unique as_of_dates from features (quarterly dates)
        feature_dates = set(feat_t["as_of_date"].values)
        
        # Filter labels to ONLY include dates that match feature dates
        # This ensures we have exactly one label row per feature row (no daily expansion)
        labels_t = labels_t[labels_t["as_of_date"].isin(feature_dates)].copy()
        
        if labels_t.empty:
            continue
        
        # Now merge features to filtered labels (exact match on date)
        # Since dates now match exactly, we can do a simple merge instead of merge_asof
        merged_t = labels_t.merge(
            feat_t.drop(columns=["ticker"]),
            on="as_of_date",
            how="inner"  # Inner join to keep only rows with both features and labels
        )
        result_list.append(merged_t)
    
    if not result_list:
        print("ERROR: No data could be merged from features and labels")
        return pd.DataFrame()
    
    df = pd.concat(result_list, ignore_index=True)

    if sector_filter is not None:
        df = df[df["sector"] == sector_filter]

    df = df.dropna(subset=[label_col])

    # choose feature columns (standardized or raw)
    prefix = "z_" if use_standardized else ""
    base_cols = [
        f"{prefix}profit_margin",
        f"{prefix}leverage_ratio",
        f"{prefix}current_ratio",
        f"{prefix}revenue_growth_yoy",
        f"{prefix}asset_growth_yoy",
        f"{prefix}capex_to_assets",
        f"{prefix}earnings_yield",
        f"{prefix}book_to_price",
        f"{prefix}volatility_6m",
    ]
    # Fundamental-only feature set
    feature_cols = base_cols

    # Only include feature columns that exist in the data
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Keep rows with label and at least some feature data (not all NaN)
    # Columns to keep for output
    cols_to_keep = ["ticker", "as_of_date", "sector", "industry", label_col] + feature_cols
    cols_to_keep = [c for c in cols_to_keep if c in df.columns]
    df = df[cols_to_keep]
    
    # Drop rows where ALL features are NaN (but allow some features to be NaN)
    # This is more lenient than dropna() which requires all columns to be non-null
    feature_data_cols = [c for c in feature_cols if c in df.columns]
    df = df[df[feature_data_cols].notna().any(axis=1)]
    
    return df


def load_modeling_data_enhanced(db_path: str,
                                horizon_key: str,
                                use_standardized: bool = True,
                                sector_filter: Optional[str] = None,
                                use_10q_only: bool = True,
                                include_earnings_quality: bool = True,
                                include_market_trends: bool = False,
                                include_industry_predictions: bool = False) -> pd.DataFrame:
    """
    Build modeling dataset using enhanced features table with:
    - Original fundamental ratios
    - Earnings quality metrics (accruals, cash flow quality, etc.)
    - Market trend features (SPX returns, volatility, momentum)
    - Industry prediction features and relative outperformance metrics
    
    This is an extended version of load_modeling_data that leverages compute_features_enhanced().
    
    Args:
        db_path: Path to SQLite database
        horizon_key: One of '6m', '12m', '18m', '24m', '36m'
        use_standardized: Whether to use z-scored features
        sector_filter: Optional filter to single sector
        use_10q_only: If True, filter out 10-K filings (quarterly only)
        include_earnings_quality: Include earnings quality metrics
        include_market_trends: Include market trend features
        include_industry_predictions: Include industry prediction features
    
    Returns:
        DataFrame with features and labels ready for modeling
    """
    conn = sqlite3.connect(db_path)
    
    # Try to load enhanced features; fall back to standard features
    try:
        feat = pd.read_sql("SELECT * FROM features_enhanced", conn)
        print("Loaded features from features_enhanced table")
    except Exception as e:
        print(f"Note: features_enhanced not available ({e}), falling back to features")
        try:
            feat = pd.read_sql("SELECT * FROM features", conn)
        except Exception as e2:
            print(f"ERROR: Could not load any features: {e2}")
            conn.close()
            return pd.DataFrame()
    
    try:
        labels = pd.read_sql("SELECT * FROM labels", conn)
    except Exception as e:
        print(f"ERROR: Could not load labels table: {e}")
        conn.close()
        return pd.DataFrame()
    
    conn.close()
    
    if feat.empty:
        print("ERROR: Features table is empty")
        return pd.DataFrame()
    
    if labels.empty:
        print("ERROR: Labels table is empty")
        return pd.DataFrame()
    
    # Prefer alpha labels; fall back to log returns if alpha not available
    label_col = f"alpha_{horizon_key}"
    if label_col not in labels.columns:
        fallback_label = f"logret_{horizon_key}"
        if fallback_label in labels.columns:
            label_col = fallback_label
            print(f"Note: Alpha label '{f'alpha_{horizon_key}'}' missing; using '{label_col}' instead.")
        else:
            print(f"ERROR: Label column '{label_col}' not found in labels table")
            print(f"Available columns: {list(labels.columns)}")
            return pd.DataFrame()

    feat["as_of_date"] = pd.to_datetime(feat["as_of_date"])
    labels["as_of_date"] = pd.to_datetime(labels["as_of_date"])

    # For each ticker separately, keep only label dates that match feature dates
    result_list = []
    for ticker in feat["ticker"].unique():
        feat_t = feat[feat["ticker"] == ticker].sort_values("as_of_date").reset_index(drop=True)
        labels_t = labels[labels["ticker"] == ticker].sort_values("as_of_date").reset_index(drop=True)
        
        if feat_t.empty or labels_t.empty:
            continue
        
        # Get unique as_of_dates from features
        feature_dates = set(feat_t["as_of_date"].values)
        
        # Filter labels to only include dates that match feature dates
        labels_t = labels_t[labels_t["as_of_date"].isin(feature_dates)].copy()
        
        if labels_t.empty:
            continue
        
        # Merge features to labels
        merged_t = labels_t.merge(
            feat_t.drop(columns=["ticker"], errors='ignore'),
            on="as_of_date",
            how="inner"
        )
        result_list.append(merged_t)
    
    if not result_list:
        print("ERROR: No data could be merged from features and labels")
        return pd.DataFrame()
    
    df = pd.concat(result_list, ignore_index=True)

    if sector_filter is not None:
        df = df[df["sector"] == sector_filter]

    df = df.dropna(subset=[label_col])

    # Build feature columns based on what's available and requested
    prefix = "z_" if use_standardized else ""
    
    # Always include base fundamental features
    base_cols = [
        f"{prefix}profit_margin",
        f"{prefix}leverage_ratio",
        f"{prefix}current_ratio",
        f"{prefix}revenue_growth_yoy",
        f"{prefix}asset_growth_yoy",
        f"{prefix}capex_to_assets",
        f"{prefix}earnings_yield",
        f"{prefix}book_to_price",
        f"{prefix}volatility_6m",
    ]
    
    # Earnings quality metrics
    eq_cols = []
    if include_earnings_quality:
        eq_cols = [
            f"{prefix}accruals_ratio",
            f"{prefix}cash_flow_quality",
            f"{prefix}earnings_persistence",
            f"{prefix}cash_earnings_ratio",
            f"{prefix}operating_leverage",
            f"{prefix}cash_conversion_efficiency",
            f"{prefix}revenue_quality",
            f"{prefix}ebitda_to_net_income",
            f"{prefix}free_cash_flow_to_net_income",
            f"{prefix}depreciation_to_assets",
        ]
    
    # Market trend features
    market_cols = []
    if include_market_trends:
        market_cols = [
            "market_trend_spx_return_1d",
            "market_trend_spx_return_1m",
            "market_trend_spx_return_3m",
            "market_trend_spx_return_6m",
            "market_trend_spx_return_12m",
            "market_trend_spx_volatility_realized_6m",
            "market_trend_spx_volatility_realized_12m",
            "market_trend_spx_trend_strength_6m",
            "market_trend_spx_momentum_signal",
            "market_trend_market_breadth_proxy",
            "market_trend_vix_proxy_volatility",
        ]
    
    # Industry prediction features
    industry_cols = []
    if include_industry_predictions:
        industry_cols = [
            "industry_pred_profit_margin_median",
            "industry_pred_leverage_median",
            "industry_pred_earnings_yield_median",
            "industry_pred_momentum_1m",
            "industry_pred_momentum_3m",
            "industry_pred_momentum_6m",
            "rel_to_industry_profit_margin",
            "rel_to_industry_leverage",
            "rel_to_industry_earnings_yield",
        ]
    
    # Combine all feature columns
    feature_cols = base_cols + eq_cols + market_cols + industry_cols
    
    # Only include columns that actually exist in the data
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    # Keep rows with label and at least some feature data
    cols_to_keep = ["ticker", "as_of_date", "sector", "industry", label_col] + feature_cols
    cols_to_keep = [c for c in cols_to_keep if c in df.columns]
    df = df[cols_to_keep]
    
    # Drop rows where ALL features are NaN (but allow some to be NaN)
    feature_data_cols = [c for c in feature_cols if c in df.columns]
    if feature_data_cols:
        df = df[df[feature_data_cols].notna().any(axis=1)]
    
    print(f"Loaded {len(df)} modeling records with {len(feature_cols)} features")
    if include_earnings_quality:
        print(f"  - {len([c for c in eq_cols if c in feature_cols])} earnings quality features")
    if include_market_trends:
        print(f"  - {len([c for c in market_cols if c in feature_cols])} market trend features")
    if include_industry_predictions:
        print(f"  - {len([c for c in industry_cols if c in feature_cols])} industry prediction features")
    
    return df


def _effective_min_train_days(unique_dates: pd.DatetimeIndex,
                              min_train_years: float,
                              test_window_days: int = TEST_WINDOW_DAYS) -> int:
    """
    Relax the minimum training window when history is short so we still form splits.
    Leaves a buffer for at least one test window.
    """
    if len(unique_dates) == 0:
        return int(min_train_years * 252)

    total_days = (unique_dates[-1] - unique_dates[0]).days
    requested_days = int(min_train_years * 252)

    buffer_days = max(test_window_days, 30)
    max_train_days = max(total_days - buffer_days, 0)

    if requested_days <= max_train_days:
        return requested_days

    relaxed_days = max(int(max_train_days * 0.8), 30)
    return relaxed_days

# ---------------------- CORRECTED SPLITTING FUNCTIONS ----------------------- #

def get_horizon_days(horizon_key: str) -> int:
    """Helper to convert horizon key (e.g., '6m') to days."""
    # Default mapping matching your configuration
    mapping = {
        "6m": 126,
        "12m": 252,
        "18m": 378,
        "24m": 504,
        "36m": 756,
    }
    return mapping.get(horizon_key, 126)

def rolling_origin_splits(dates: np.ndarray,
                          horizon_days: int,
                          min_train_years: int = 5,
                          test_window_days: int = 252,
                          n_splits: int = 10) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generate rolling-origin splits with LOOK-AHEAD BIAS PROTECTION.
    
    Logic:
    1. Origin moves forward in time.
    2. Test window is [Origin, Origin + test_window].
    3. Train window is [Start, Origin - horizon_days]. 
       (We must exclude recent data where the label wouldn't be known yet at Origin)
    """

    dates = pd.to_datetime(dates)
    unique_dates = np.sort(pd.unique(dates))
    
    if len(unique_dates) < 2:
        return []

    # Calculate earliest possible origin
    min_train_days = int(min_train_years * 252)
    start_date = unique_dates[0]
    min_origin_date = start_date + pd.Timedelta(days=min_train_days + horizon_days)
    
    # Filter valid origins
    valid_origins = unique_dates[unique_dates >= min_origin_date]
    
    # --- FIX: Fallback if constraints are too strict ---
    if len(valid_origins) == 0:
        print(f"  [Warning] Data span too short for min_train_years={min_train_years}. Relaxing constraint...")
        # Try to use at least 50% of data for train
        mid_point = unique_dates[int(len(unique_dates) * 0.5)]
        valid_origins = unique_dates[unique_dates >= mid_point]
        if len(valid_origins) == 0:
            return []

    # Select N evenly spaced origins, but ensure uniqueness
    if len(valid_origins) < n_splits:
        selected_origins = valid_origins # Use all available if fewer than n_splits
    else:
        indices = np.linspace(0, len(valid_origins) - 1, num=n_splits, dtype=int)
        indices = np.unique(indices) # Remove duplicates
        selected_origins = valid_origins[indices]
    
    splits = []
    for origin in selected_origins:
        # TEST: From Origin to Origin + Window
        test_start = origin
        test_end = origin + pd.Timedelta(days=test_window_days)
        
        # TRAIN: Start to (Origin - Horizon)
        train_cutoff = origin - pd.Timedelta(days=horizon_days)
        
        train_mask = (dates <= train_cutoff)
        test_mask = (dates > test_start) & (dates <= test_end)
        
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        
        if len(test_idx) > 0 and len(train_idx) > 50: # Ensure min training size
            splits.append((train_idx, test_idx))
            
    return splits

def iterative_date_range_splits(dates: np.ndarray,
                                horizon_days: int,
                                n_folds: int = 5,
                                min_train_years: int = 5) -> List[Tuple[np.ndarray, np.ndarray, str, str]]:
    """
    Generate Walk-Forward K-Fold splits (Expanding Window).
    Ensures test sets cover the entire timeline sequentially.
    
    Structure:
    - Divide the valid timeline (after min_train) into N segments.
    - Fold 1: Train [Start, T1-lag], Test [T1, T2]
    - Fold 2: Train [Start, T2-lag], Test [T2, T3]
    """
    dates = pd.to_datetime(dates)
    unique_dates = np.sort(pd.unique(dates))
    
    if len(unique_dates) < 5: 
        return []

    start_date = unique_dates[0]
    end_date = unique_dates[-1]
    
    # Valid testing period starts after minimum training req
    min_train_duration = pd.Timedelta(days=int(min_train_years * 252) + horizon_days)
    first_test_start = start_date + min_train_duration
    
    # --- FIX: Relax constraint if history is too short ---
    if first_test_start >= end_date:
        # If strict min_train consumes entire history, use 60% train / 40% test split logic
        approx_start_idx = int(len(unique_dates) * 0.6)
        first_test_start = unique_dates[approx_start_idx]
        print(f"  [IterCV] History too short. Relaxing first test date to {first_test_start.date()}")

    # Generate N+1 evenly spaced dates covering the testing period
    try:
        test_boundaries = pd.date_range(start=first_test_start, end=end_date, periods=n_folds+1)
    except Exception:
        # Fallback for very weird date ranges
        return []
    
    splits = []
    for i in range(n_folds):
        fold_test_start = test_boundaries[i]
        fold_test_end = test_boundaries[i+1]
        
        # Train cutoff: strictly before test start minus horizon
        train_cutoff = fold_test_start - pd.Timedelta(days=horizon_days)
        
        train_mask = (dates <= train_cutoff)
        test_mask = (dates > fold_test_start) & (dates <= fold_test_end)
        
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        
        if len(test_idx) > 0 and len(train_idx) > 25:
            splits.append((
                train_idx, 
                test_idx, 
                fold_test_start.strftime("%Y-%m-%d"), 
                fold_test_end.strftime("%Y-%m-%d")
            ))
            
    return splits

def time_window_splits(dates: np.ndarray,
                       horizon_days: int,
                       window_years: int = 3,
                       overlap_years: int = 1,
                       min_train_years: int = 5) -> List[Tuple[np.ndarray, np.ndarray, str, str]]:
    """
    Sliding Window Splits (Rolling Window).
    Train on older data, Test on specific moving window.
    """
    dates = pd.to_datetime(dates)
    unique_dates = np.sort(pd.unique(dates))
    
    if len(unique_dates) < 2: 
        return []
        
    start_date = unique_dates[0]
    max_date = unique_dates[-1]
    
    # Logic:
    # 1. Define window size and step
    window_delta = pd.Timedelta(days=int(window_years * 252))
    step_delta = pd.Timedelta(days=int((window_years - overlap_years) * 252))
    min_train_delta = pd.Timedelta(days=int(min_train_years * 252))
    
    splits = []
    
    # Start the first window such that we have enough training data before it
    current_window_start = start_date + min_train_delta + pd.Timedelta(days=horizon_days)
    
    while current_window_start < max_date:
        current_window_end = min(current_window_start + window_delta, max_date)
        
        # Train cutoff ensures no label overlap with test window
        train_cutoff = current_window_start - pd.Timedelta(days=horizon_days)
        
        train_mask = (dates <= train_cutoff)
        test_mask = (dates >= current_window_start) & (dates < current_window_end)
        
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        
        if len(test_idx) > 0 and len(train_idx) > 0:
            splits.append((
                train_idx,
                test_idx,
                pd.Timestamp(current_window_start).strftime("%Y-%m-%d"),
                pd.Timestamp(current_window_end).strftime("%Y-%m-%d")
            ))
        
        # Advance window
        current_window_start += step_delta
        
        if current_window_start >= max_date:
            break
            
    return splits

def sector_based_splits(df: pd.DataFrame,
                       dates: np.ndarray,
                       horizon_days: int,
                       min_train_years: int = 5) -> List[Tuple[np.ndarray, np.ndarray, str]]:
    """
    Generates splits stratified by sector using the standard Rolling Origin logic.
    """
    # Use the corrected rolling origin function to get base time splits
    base_splits = rolling_origin_splits(dates, horizon_days, min_train_years, n_splits=5)
    
    sector_splits = []
    sectors = df["sector"].unique()
    
    # For efficiency, only use a subset of time splits (e.g., first, middle, last)
    # or just the last 3 to see modern performance per sector
    indices_to_use = range(len(base_splits))[-3:] if len(base_splits) > 3 else range(len(base_splits))
    
    for i in indices_to_use:
        train_idx, test_idx = base_splits[i]
        
        for sector in sectors:
            if pd.isna(sector): continue
            
            # Intersection of Time Mask AND Sector Mask
            # Note: We do NOT filter train by sector (train on all, test on sector)
            # This tests "Does a general model work on this specific sector?"
            
            # If you want "Train on Sector X, Test on Sector X", filter both.
            # Usually general models are more robust. Let's keep Train=All, Test=Sector.
            
            sector_mask = (df["sector"] == sector).values
            sector_test_idx = np.intersect1d(test_idx, np.where(sector_mask)[0])
            
            if len(sector_test_idx) > 50: # Only keep if meaningful test size
                sector_splits.append((train_idx, sector_test_idx, str(sector)))
                
    return sector_splits



def nested_cv_fit(model_spec: ModelSpec,
                  X_train: np.ndarray,
                  y_train: np.ndarray) -> object:
    """
    Run (nested-ish) hyperparameter tuning with TimeSeriesSplit inside training window.
    For small datasets, skip inner CV and use single fit with default parameters.
    """
    # For small training sets, skip inner CV entirely - just use default params
    if len(X_train) < 50:
        print(f"[no CV]", end="", flush=True)
        model_spec.estimator.fit(X_train, y_train)
        return model_spec.estimator
    
    if not model_spec.param_grid:
        # models without hyperparameters
        print(f"[no params]", end="", flush=True)
        model_spec.estimator.fit(X_train, y_train)
        return model_spec.estimator

    # Only use 2 CV folds for small data instead of 3
    n_cv_splits = 2 if len(X_train) < 100 else 3
    tscv = TimeSeriesSplit(n_splits=n_cv_splits)
    
    # Use n_jobs=1 (serial) for small datasets - parallelization overhead kills performance
    n_jobs = 1 if len(X_train) < 100 else -1
    
    # print(f"[DEBUG] GridCV with cv={n_cv_splits}, n_jobs={n_jobs}, param_grid={model_spec.param_grid}", flush=True)
    
    gs = GridSearchCV(
        estimator=model_spec.estimator,
        param_grid=model_spec.param_grid,
        cv=tscv,
        scoring="neg_mean_squared_error",
        n_jobs=n_jobs,
        verbose=0,
        error_score="raise"  # Fail fast if there's an error
    )
    try:
        gs.fit(X_train, y_train)
    except Exception as e:
        print(f"\n[ERROR in GridSearchCV]: {e}")
        print(f"  Falling back to default params fit...")
        model_spec.estimator.fit(X_train, y_train)
        return model_spec.estimator
    
    return gs.best_estimator_


def portfolio_diagnostics(pred: np.ndarray,
                          realized: np.ndarray,
                          q: float = 0.1) -> Dict[str, float]:
    """
    Simple long-short portfolio diagnostics:
    - Long top q quantile of predictions, short bottom q.
    - Report mean returns for long, short, and long-short.
    """
    df = pd.DataFrame({"pred": pred, "ret": realized}).dropna()
    if df.empty:
        return {}

    lo_thresh = df["pred"].quantile(q)
    hi_thresh = df["pred"].quantile(1 - q)

    long_port = df[df["pred"] >= hi_thresh]["ret"]
    short_port = df[df["pred"] <= lo_thresh]["ret"]

    long_mean = long_port.mean()
    short_mean = short_port.mean()
    ls_mean = long_mean - short_mean

    return {
        "long_mean": float(long_mean),
        "short_mean": float(short_mean),
        "long_short_mean": float(ls_mean),
        "n_long": int(long_port.shape[0]),
        "n_short": int(short_port.shape[0]),
    }


def run_backtest(db_path: str,
                 horizon_key: str,
                 use_standardized: bool = True,
                 use_pca: bool = False,
                 sector_filter: Optional[str] = None,
                 use_10q_only: bool = True,
                 collect_feature_importance: bool = False,
                 importance_n_repeats: int = 5) -> pd.DataFrame:
    """
    Run rolling-origin backtest for a given horizon and feature variant.
    Returns a dataframe of out-of-sample predictions and realized returns.
    
    Args:
        db_path: Path to SQLite database
        horizon_key: One of '6m', '12m', '18m', '24m', '36m'
        use_standardized: Whether to use z-scored features
        use_pca: Whether to apply PCA dimensionality reduction
        sector_filter: Optional filter to single sector
        use_10q_only: If True, filter out 10-K filings (quarterly only)
        collect_feature_importance: If True, compute and return feature importances
        importance_n_repeats: Number of repeats for permutation importance fallback
    """
    print(f"\n[Backtest] Loading modeling data (10-Q only: {use_10q_only})...")
    df = load_modeling_data(db_path, horizon_key, use_standardized, sector_filter, use_10q_only)
    label_col = f"alpha_{horizon_key}" if f"alpha_{horizon_key}" in df.columns else f"logret_{horizon_key}"

    feature_cols = [c for c in df.columns if c not in ["ticker", "as_of_date", "sector", "industry", label_col]]
    X = df[feature_cols].values
    y = df[label_col].values
    dates = df["as_of_date"].values

    print(f"[Backtest] Data: {X.shape[0]} samples × {X.shape[1]} features")
    
    # Prepare features: remove all-NaN columns and impute remaining
    X, valid_feature_cols = prepare_features_for_modeling(X, feature_cols)

    # --- DIAGNOSTIC START ---
    print("\n[Data Diagnostic] Checking feature correlations...")
    
    # Create a temporary dataframe of the processed features
    X_df = pd.DataFrame(X, columns=valid_feature_cols)
    
    # 1. Check for Constant Columns (Variance ~ 0)
    variances = X_df.var()
    dead_cols = variances[variances < 1e-6].index.tolist()
    if dead_cols:
        print(f"  WARNING: The following columns have near-zero variance (likely 100% imputed): {dead_cols}")
        
    # 2. Check Correlation Matrix
    corr_matrix = X_df.corr().abs()
    print("  High correlations (>0.95):")
    # Iterate over the triangle of the matrix to find duplicates
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if corr_matrix.iloc[i, j] > 0.95:
                print(f"    {corr_matrix.columns[i]} <--> {corr_matrix.columns[j]}: {corr_matrix.iloc[i, j]:.4f}")
    # --- DIAGNOSTIC END ---

    n_samples, n_features = X.shape
    print(f"[Backtest] After feature prep: {X.shape[0]} samples × {X.shape[1]} features")

    horizon_days = get_horizon_days(horizon_key)
    print(f"[Backtest] Generating rolling-origin splits (horizon lag: {horizon_days} days)...")
    
    splits = rolling_origin_splits(
        dates, 
        horizon_days=horizon_days, 
        min_train_years=MIN_TRAIN_YEARS,
        n_splits=10 # Explicit split count prevents "fraction of percent" issues
    )

    all_results = []
    feature_importance_records = [] if collect_feature_importance else None
    feature_importance_records = [] if collect_feature_importance else None

    # Use GPU-accelerated models if available
    if GPU_AVAILABLE and create_gpu_model_specs is not None:
        model_specs = create_gpu_model_specs(use_pca=use_pca, n_components=min(5, n_features), 
                                            n_features=n_features, n_samples=n_samples)
        print(f"[Backtest] Using GPU-accelerated models (5-20x speedup expected)")
    else:
        # Create model specs with actual data analysis for PCA optimization
        model_specs = make_model_specs(use_pca=use_pca, 
                                      n_components=min(5, n_features),
                                      n_features=n_features, 
                                      n_samples=n_samples,
                                      X_for_pca=X,  # Analyze actual data for optimal PCA components
                                      variance_threshold=0.90)  # Target 90% variance explained

    print(f"[Backtest] Processing {len(model_specs)} models × {len(splits)} splits = {len(model_specs) * len(splits)} model-splits\n")

    for model_idx, model_spec in enumerate(model_specs):
        print(f"[Model {model_idx+1}/{len(model_specs)}] {model_spec.name}")
        all_preds = np.full_like(y, fill_value=np.nan, dtype=float)
        all_models = []

        for split_idx, (train_idx, test_idx) in enumerate(splits):
            X_train, y_train = X[train_idx], y[train_idx]
            X_test = X[test_idx]

            # Baseline mean-only model
            if model_spec.name == "baseline_mean":
                mean_ret = np.nanmean(y_train)
                all_preds[test_idx] = mean_ret
                continue

            # Debug output: only every 10 splits or at key milestones
            if (split_idx % 10) == 0 or split_idx == len(splits) - 1:
                print(f"  Split {split_idx+1}/{len(splits)}: train={len(X_train)}, test={len(X_test)}", flush=True)
            
            model = nested_cv_fit(model_spec, X_train, y_train)
            y_pred = model.predict(X_test)
            all_preds[test_idx] = y_pred
            all_models.append(model)

            if collect_feature_importance:
                fi_df = compute_feature_importance_for_model(
                    model=model,
                    X_ref=X_train,
                    y_ref=y_train,
                    feature_names=valid_feature_cols,
                    n_repeats=importance_n_repeats,
                )
                if not fi_df.empty:
                    fi_df["model"] = model_spec.name
                    fi_df["cv_strategy"] = "rolling_origin"
                    fi_df["fold_name"] = f"rolling_origin_{split_idx}"
                    fi_df["fold_weight"] = len(test_idx)
                    fi_df["horizon"] = horizon_key
                    fi_df["use_pca"] = use_pca
                    fi_df["use_standardized"] = use_standardized
                    feature_importance_records.append(fi_df)

        # Evaluate full out-of-sample performance
        mask = ~np.isnan(all_preds)
        if mask.sum() == 0:
            continue

        r2 = r2_score(y[mask], all_preds[mask])
        rmse = math.sqrt(mean_squared_error(y[mask], all_preds[mask]))
        corr = np.corrcoef(y[mask], all_preds[mask])[0, 1]

        port_stats = portfolio_diagnostics(all_preds[mask], y[mask])

        print(f"  Result: R2={r2:.3f}, RMSE={rmse:.4f}, Corr={corr:.3f}, LS={port_stats.get('long_short_mean', np.nan):.4f}\n")

        # Collect per-observation results
        model_results = df.loc[mask, ["ticker", "as_of_date", "sector", "industry"]].copy()
        model_results["y_true"] = y[mask]
        model_results["y_pred"] = all_preds[mask]
        model_results["model"] = model_spec.name
        model_results["horizon"] = horizon_key
        model_results["use_standardized"] = use_standardized
        model_results["use_pca"] = use_pca
        model_results["cv_strategy"] = "rolling_origin"

        all_results.append(model_results)

    if not all_results:
        if collect_feature_importance:
            fi_df = pd.concat(feature_importance_records, ignore_index=True) if feature_importance_records else pd.DataFrame()
            return pd.DataFrame(), fi_df
        return pd.DataFrame()

    results_df = pd.concat(all_results, ignore_index=True)

    if collect_feature_importance:
        fi_df = pd.concat(feature_importance_records, ignore_index=True) if feature_importance_records else pd.DataFrame()
        return results_df, fi_df

    return results_df


def run_iterative_cv(db_path: str,
                     horizon_key: str,
                     use_standardized: bool = True,
                     use_pca: bool = False,
                     sector_filter: Optional[str] = None,
                     cv_strategy: str = "date_range",
                     use_10q_only: bool = True,
                     collect_feature_importance: bool = False,
                     importance_n_repeats: int = 5) -> pd.DataFrame:
    """
    Run iterative cross-validation with multiple splitting strategies.
    
    Args:
        db_path: Path to SQLite database
        horizon_key: Label horizon ('6m', '12m', etc.)
        use_standardized: Whether to use z-scored features
        use_pca: Whether to apply PCA
        sector_filter: Optional filter to single sector
        cv_strategy: One of 'date_range', 'sector_based', 'time_window', or 'all'
        use_10q_only: If True, filter out 10-K filings (quarterly only)
        collect_feature_importance: If True, compute fold-level feature importances
        importance_n_repeats: Number of repeats for permutation importance fallback
    
    Returns:
        DataFrame with predictions, actual returns, fold information, and performance metrics
    """
    feature_importance_records = [] if collect_feature_importance else None

    df = load_modeling_data(db_path, horizon_key, use_standardized, sector_filter, use_10q_only)
    label_col = f"alpha_{horizon_key}" if f"alpha_{horizon_key}" in df.columns else f"logret_{horizon_key}"
    
    if df.empty:
        print(f"No data available for {horizon_key}")
        return pd.DataFrame()

    feature_cols = [c for c in df.columns if c not in ["ticker", "as_of_date", "sector", "industry", label_col]]
    X = df[feature_cols].values
    y = df[label_col].values
    dates = df["as_of_date"].values
    
    # Prepare features: remove all-NaN columns and impute remaining
    X, valid_feature_cols = prepare_features_for_modeling(X, feature_cols)
    
    n_samples, n_features = X.shape
    dates_dt = pd.to_datetime(dates)
    unique_dates = pd.DatetimeIndex(np.sort(dates_dt.unique()))
    effective_min_train_days = _effective_min_train_days(unique_dates, MIN_TRAIN_YEARS, TEST_WINDOW_DAYS)
    effective_min_train_years = max(1.0, effective_min_train_days / 252)
    min_test_obs = 25

    if effective_min_train_years < MIN_TRAIN_YEARS:
        print(f"[IterCV] Relaxing min_train_years to {effective_min_train_years:.2f} based on available history.")
    
    horizon_days = get_horizon_days(horizon_key)
    
    if cv_strategy == "date_range":
        splits_list = [("date_range_fold_%d" % i, train_idx, test_idx, f"{fold_start}", f"{fold_end}")
                      for i, (train_idx, test_idx, fold_start, fold_end) 
                      in enumerate(iterative_date_range_splits(dates, horizon_days=horizon_days, n_folds=5))]
                      
    elif cv_strategy == "time_window":
        splits_list = [("time_window_fold_%d" % i, train_idx, test_idx, f"{win_start}", f"{win_end}")
                      for i, (train_idx, test_idx, win_start, win_end)
                      in enumerate(time_window_splits(dates, horizon_days=horizon_days, window_years=3))]
                      
    elif cv_strategy == "sector_based":
        splits_list = [("sector_%s" % sector, train_idx, test_idx, sector, None)
                      for train_idx, test_idx, sector
                      in sector_based_splits(df, dates, horizon_days=horizon_days)]



    # Final chronological fallback (guarded by minimum test size)
    if len(splits_list) == 0:
        order = np.argsort(dates_dt)
        n = len(order)
        min_test_required = min(min_test_obs, n - 1) if n > 1 else 0
        if n < 2 or min_test_required == 0:
            print("[IterCV] Not enough samples to form even a fallback split")
            if collect_feature_importance:
                return pd.DataFrame(), pd.DataFrame()
            return pd.DataFrame()

        train_cut = max(int(n * 0.7), 1)
        max_train = max(n - min_test_required, 1)
        train_cut = min(train_cut, max_train)
        train_idx = order[:train_cut]
        test_idx = order[train_cut:]

        if len(test_idx) < min_test_required:
            train_cut = max(n - min_test_required, 1)
            train_idx = order[:train_cut]
            test_idx = order[train_cut:]

        if len(test_idx) > 0:
            train_end = pd.to_datetime(dates[train_idx]).max()
            test_end = pd.to_datetime(dates[test_idx]).max()
            splits_list = [("fallback_chrono", train_idx, test_idx, str(train_end.date()), str(test_end.date()))]
            print(f"[IterCV] Using fallback chronological split with test size {len(test_idx)}.")
        else:
            print("[IterCV] No test samples available even after fallback logic.")
            if collect_feature_importance:
                return pd.DataFrame(), pd.DataFrame()
            return pd.DataFrame()

    all_results = []
    
    # Use GPU-accelerated models if available
    if GPU_AVAILABLE and create_gpu_model_specs is not None:
        model_specs = create_gpu_model_specs(use_pca=use_pca, n_components=min(5, n_features), 
                                            n_features=n_features, n_samples=n_samples)
        print(f"[IterCV] Using GPU-accelerated models (5-20x speedup expected)")
    else:
        # Create model specs with actual data analysis for PCA optimization
        model_specs = make_model_specs(use_pca=use_pca, 
                                      n_components=min(5, n_features),
                                      n_features=n_features, 
                                      n_samples=n_samples,
                                      X_for_pca=X,  # Analyze actual data for optimal PCA components
                                      variance_threshold=0.90)  # Target 90% variance explained

    print(f"\n[IterCV] Strategy: {cv_strategy.upper()}")
    print(f"[IterCV] Folds: {len(splits_list)} | Models: {len(model_specs)} | Total model-folds: {len(splits_list) * len(model_specs)}")
    print(f"[IterCV] Processing...\n")

    for fold_idx, (fold_name, train_idx, test_idx, date_start, date_end) in enumerate(splits_list):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        if len(y_train) < 10 or len(y_test) < 1:
            continue

        # Only print fold info every 10 folds or at milestones
        if (fold_idx % 10) == 0 or fold_idx == len(splits_list) - 1:
            print(f"[Fold {fold_idx+1}/{len(splits_list)}] {fold_name} | Train: {len(train_idx)} | Test: {len(test_idx)}")

        for model_spec in model_specs:
            try:
                # Fit model
                model = nested_cv_fit(model_spec, X_train, y_train)
                y_pred = model.predict(X_test)

                # Evaluate
                valid_mask = ~(np.isnan(y_test) | np.isnan(y_pred))
                if valid_mask.sum() < 2:
                    continue

                r2 = r2_score(y_test[valid_mask], y_pred[valid_mask])
                rmse = math.sqrt(mean_squared_error(y_test[valid_mask], y_pred[valid_mask]))
                corr = np.corrcoef(y_test[valid_mask], y_pred[valid_mask])[0, 1]

                port_stats = portfolio_diagnostics(y_pred[valid_mask], y_test[valid_mask])

                # Collect results with fold metadata
                test_indices = test_idx[valid_mask]
                fold_results = df.iloc[test_indices][["ticker", "as_of_date", "sector", "industry"]].copy()
                fold_results["y_true"] = y_test[valid_mask]
                fold_results["y_pred"] = y_pred[valid_mask]
                fold_results["model"] = model_spec.name
                fold_results["horizon"] = horizon_key
                fold_results["cv_strategy"] = cv_strategy
                fold_results["fold_name"] = fold_name
                fold_results["fold_start_date"] = date_start
                fold_results["fold_end_date"] = date_end
                fold_results["fold_r2"] = r2
                fold_results["fold_rmse"] = rmse
                fold_results["fold_corr"] = corr
                fold_results["fold_long_short_ret"] = port_stats.get("long_short_mean", np.nan)
                fold_results["fold_n_samples"] = len(test_idx)

                if collect_feature_importance:
                    fi_df = compute_feature_importance_for_model(
                        model=model,
                        X_ref=X_train,
                        y_ref=y_train,
                        feature_names=valid_feature_cols,
                        n_repeats=importance_n_repeats,
                    )
                    if not fi_df.empty:
                        fi_df["model"] = model_spec.name
                        fi_df["cv_strategy"] = cv_strategy
                        fi_df["fold_name"] = fold_name
                        fi_df["fold_weight"] = len(test_idx)
                        fi_df["horizon"] = horizon_key
                        fi_df["use_pca"] = use_pca
                        fi_df["use_standardized"] = use_standardized
                        feature_importance_records.append(fi_df)

                all_results.append(fold_results)

            except Exception as e:
                # Only print errors, don't spam output
                pass

    if not all_results:
        print("[IterCV] No results collected")
        if collect_feature_importance:
            fi_df = pd.concat(feature_importance_records, ignore_index=True) if feature_importance_records else pd.DataFrame()
            return pd.DataFrame(), fi_df
        return pd.DataFrame()

    results_df = pd.concat(all_results, ignore_index=True)
    fi_df = pd.concat(feature_importance_records, ignore_index=True) if collect_feature_importance and feature_importance_records else (pd.DataFrame() if collect_feature_importance else None)
    
    # Summary statistics by fold
    fold_summary = results_df.groupby("fold_name").agg({
        "fold_r2": "first",
        "fold_rmse": "first",
        "fold_corr": "first",
        "fold_long_short_ret": "first",
        "y_pred": "count"
    }).rename(columns={"y_pred": "n_predictions"})
    
    print(f"\n[IterCV] Summary ({cv_strategy}):")
    print(fold_summary)
    
    if collect_feature_importance:
        return results_df, fi_df
    
    return results_df


def run_all_cv_strategies(db_path: str,
                          horizon_key: str,
                          use_standardized: bool = True,
                          use_pca: bool = False,
                          use_10q_only: bool = True,
                          collect_feature_importance: bool = False,
                          importance_n_repeats: int = 5) -> Dict[str, pd.DataFrame]:
    """
    Run all available cross-validation strategies and return aggregated results.
    
    Args:
        db_path: Path to SQLite database
        horizon_key: Label horizon ('6m', '12m', etc.)
        use_standardized: Whether to use z-scored features
        use_pca: Whether to apply PCA
        use_10q_only: If True, filter out 10-K filings (quarterly only)
        collect_feature_importance: If True, also return consolidated feature importances
        importance_n_repeats: Number of repeats for permutation importance fallback
    
    Returns:
        If collect_feature_importance is False:
            Dictionary with keys 'rolling_origin', 'date_range', 'time_window', 'sector_based'
            and corresponding result DataFrames
        If collect_feature_importance is True:
            Tuple of (results_dict, feature_importance_df)
    """
    results = {}
    feature_importance_frames = [] if collect_feature_importance else None
    
    print(f"\n{'='*70}")
    print(f"Running comprehensive cross-validation for horizon: {horizon_key} (10-Q only: {use_10q_only})")
    print(f"{'='*70}")
    
    # Rolling origin (original method)
    print("\n1. ROLLING ORIGIN BACKTEST")
    print("-" * 70)
    if collect_feature_importance:
        ro_results, ro_fi = run_backtest(
            db_path,
            horizon_key,
            use_standardized,
            use_pca,
            use_10q_only=use_10q_only,
            collect_feature_importance=True,
            importance_n_repeats=importance_n_repeats,
        )
        results["rolling_origin"] = ro_results
        feature_importance_frames.append(ro_fi)
    else:
        results["rolling_origin"] = run_backtest(db_path, horizon_key, use_standardized, use_pca, use_10q_only=use_10q_only)
    
    # Iterative date range
    print("\n2. ITERATIVE DATE RANGE CROSS-VALIDATION")
    print("-" * 70)
    if collect_feature_importance:
        dr_results, dr_fi = run_iterative_cv(
            db_path,
            horizon_key,
            use_standardized,
            use_pca,
            cv_strategy="date_range",
            use_10q_only=use_10q_only,
            collect_feature_importance=True,
            importance_n_repeats=importance_n_repeats,
        )
        results["date_range"] = dr_results
        feature_importance_frames.append(dr_fi)
    else:
        results["date_range"] = run_iterative_cv(db_path, horizon_key, use_standardized, use_pca, 
                                             cv_strategy="date_range", use_10q_only=use_10q_only)
    
    # Time window
    print("\n3. TIME WINDOW CROSS-VALIDATION")
    print("-" * 70)
    if collect_feature_importance:
        tw_results, tw_fi = run_iterative_cv(
            db_path,
            horizon_key,
            use_standardized,
            use_pca,
            cv_strategy="time_window",
            use_10q_only=use_10q_only,
            collect_feature_importance=True,
            importance_n_repeats=importance_n_repeats,
        )
        results["time_window"] = tw_results
        feature_importance_frames.append(tw_fi)
    else:
        results["time_window"] = run_iterative_cv(db_path, horizon_key, use_standardized, use_pca,
                                              cv_strategy="time_window", use_10q_only=use_10q_only)
    
    # Sector based
    print("\n4. SECTOR-BASED CROSS-VALIDATION")
    print("-" * 70)
    if collect_feature_importance:
        sb_results, sb_fi = run_iterative_cv(
            db_path,
            horizon_key,
            use_standardized,
            use_pca,
            cv_strategy="sector_based",
            use_10q_only=use_10q_only,
            collect_feature_importance=True,
            importance_n_repeats=importance_n_repeats,
        )
        results["sector_based"] = sb_results
        feature_importance_frames.append(sb_fi)
    else:
        results["sector_based"] = run_iterative_cv(db_path, horizon_key, use_standardized, use_pca,
                                               cv_strategy="sector_based", use_10q_only=use_10q_only)

    if collect_feature_importance:
        non_empty_frames = [fi for fi in feature_importance_frames if isinstance(fi, pd.DataFrame)]
        feature_importance_df = pd.concat(non_empty_frames, ignore_index=True) if non_empty_frames else pd.DataFrame()
    else:
        feature_importance_df = None
    
    # Aggregate and display summary statistics
    print(f"\n{'='*70}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*70}")
    
    for strategy_name, strategy_results in results.items():
        if not strategy_results.empty:
            print(f"\n{strategy_name.upper()}:")
            print(f"  Total predictions: {len(strategy_results)}")
            print(f"  Avg R²: {strategy_results['y_pred'].corr(strategy_results['y_true'])**2:.4f}")
            print(f"  Avg correlation: {strategy_results['y_pred'].corr(strategy_results['y_true']):.4f}")
            
            # Compute overall performance
            mask = ~(np.isnan(strategy_results["y_pred"]) | np.isnan(strategy_results["y_true"]))
            if mask.sum() > 0:
                overall_r2 = r2_score(strategy_results.loc[mask, "y_true"],
                                     strategy_results.loc[mask, "y_pred"])
                overall_rmse = math.sqrt(mean_squared_error(strategy_results.loc[mask, "y_true"],
                                                            strategy_results.loc[mask, "y_pred"]))
                print(f"  Overall R²: {overall_r2:.4f}")
                print(f"  Overall RMSE: {overall_rmse:.4f}")
    
    if collect_feature_importance:
        return results, feature_importance_df

    return results


def generate_model_performance_summary(cv_results: Dict[str, pd.DataFrame],
                                      horizon_key: str,
                                      output_file: Optional[str] = None) -> pd.DataFrame:
    """
    Generate a clean, comprehensive summary of model performance across all CV strategies.
    
    Takes raw CV results (dict of DataFrames from run_all_cv_strategies) and produces
    a single summary table showing each model's performance metrics aggregated across
    all folds and strategies.
    
    Args:
        cv_results: Dictionary of DataFrames from run_all_cv_strategies
        horizon_key: Label horizon (e.g., '6m', '12m')
        output_file: Optional path to save summary as CSV
    
    Returns:
        DataFrame with one row per model showing aggregated performance metrics:
        - model: Model name (linear, ridge, lasso, rf, gbr, mlp, xgb, xgb_gpu, etc.)
        - n_predictions: Total number of out-of-sample predictions
        - r2_mean: Mean R² score across all CV folds and strategies
        - r2_std: Standard deviation of R² (robustness measure)
        - rmse_mean: Mean RMSE
        - rmse_std: Standard deviation of RMSE
        - corr_mean: Mean prediction-realization correlation
        - corr_std: Std dev of correlation
        - long_short_mean: Mean long-short portfolio return
        - long_short_std: Std dev of long-short return
        - best_cv_strategy: Which CV strategy gave best R²
        - worst_cv_strategy: Which CV strategy gave worst R²
    """
    all_results = []
    
    # Combine all CV strategies
    combined_df = pd.concat(cv_results.values(), ignore_index=True)
    
    if combined_df.empty:
        print("No results to summarize")
        return pd.DataFrame()
    
    # Get unique models
    models = combined_df["model"].unique()
    
    print(f"\n{'='*80}")
    print(f"MODEL PERFORMANCE SUMMARY | Horizon: {horizon_key}")
    print(f"{'='*80}\n")
    
    for model in sorted(models):
        model_data = combined_df[combined_df["model"] == model]
        
        # Compute metrics only for valid predictions
        # Filter 1: Not NaN or Inf
        valid_mask = ~(np.isnan(model_data["y_pred"]) | np.isnan(model_data["y_true"]))
        valid_mask = valid_mask & ~(np.isinf(model_data["y_pred"]) | np.isinf(model_data["y_true"]))
        
        # Filter 2: Predictions within reasonable range (±10x the range of actual returns)
        # This catches models that explode numerically on small folds
        y_true_range = model_data.loc[valid_mask, "y_true"].max() - model_data.loc[valid_mask, "y_true"].min()
        pred_limit = 10 * y_true_range  # Allow ±10x the range of actual data
        
        if pred_limit > 0:
            valid_mask = valid_mask & (model_data["y_pred"].abs() <= pred_limit)
        
        if valid_mask.sum() == 0:
            continue
        
        y_true = model_data.loc[valid_mask, "y_true"].values
        y_pred = model_data.loc[valid_mask, "y_pred"].values
        
        # Core metrics
        r2_scores = []
        rmse_scores = []
        corr_scores = []
        long_short_rets = []
        
        # Compute per-fold metrics (for std deviation)
        for fold in model_data["fold_name"].unique():
            fold_mask = (model_data["fold_name"] == fold) & valid_mask
            if fold_mask.sum() < 2:
                continue
            
            fold_y_true = model_data.loc[fold_mask, "y_true"].values
            fold_y_pred = model_data.loc[fold_mask, "y_pred"].values
            
            try:
                r2 = r2_score(fold_y_true, fold_y_pred)
                r2_scores.append(r2)
            except:
                pass
            
            try:
                rmse = math.sqrt(mean_squared_error(fold_y_true, fold_y_pred))
                rmse_scores.append(rmse)
            except:
                pass
            
            try:
                corr = np.corrcoef(fold_y_true, fold_y_pred)[0, 1]
                if not np.isnan(corr):
                    corr_scores.append(corr)
            except:
                pass
            
            try:
                port_stats = portfolio_diagnostics(fold_y_pred, fold_y_true)
                long_short_rets.append(port_stats["long_short_mean"])
            except:
                pass
        
        # Overall metrics (with validation for inf/NaN)
        try:
            overall_r2 = r2_score(y_true, y_pred)
            # Cap extreme R² values
            if np.isinf(overall_r2) or np.isnan(overall_r2):
                overall_r2 = np.nan
            elif overall_r2 > 1.0:
                overall_r2 = 1.0
            elif overall_r2 < -100:
                overall_r2 = np.nan
        except:
            overall_r2 = np.nan
        
        try:
            overall_rmse = math.sqrt(mean_squared_error(y_true, y_pred))
            if np.isinf(overall_rmse) or np.isnan(overall_rmse) or overall_rmse > 1000:
                overall_rmse = np.nan
        except:
            overall_rmse = np.nan
        
        try:
            overall_corr = np.corrcoef(y_true, y_pred)[0, 1]
            if np.isnan(overall_corr):
                overall_corr = 0.0
        except:
            overall_corr = np.nan
        
        overall_port = portfolio_diagnostics(y_pred, y_true)
        
        # Find best and worst CV strategies for this model
        strategy_r2s = {}
        for strategy in model_data["cv_strategy"].unique():
            strat_mask = (model_data["cv_strategy"] == strategy) & valid_mask
            if strat_mask.sum() > 1:
                strat_y_true = model_data.loc[strat_mask, "y_true"].values
                strat_y_pred = model_data.loc[strat_mask, "y_pred"].values
                try:
                    strat_r2 = r2_score(strat_y_true, strat_y_pred)
                    # Only include valid R² values
                    if not (np.isinf(strat_r2) or np.isnan(strat_r2) or strat_r2 < -100):
                        strategy_r2s[strategy] = strat_r2
                except:
                    pass
        
        best_strategy = max(strategy_r2s, key=strategy_r2s.get) if strategy_r2s else "N/A"
        worst_strategy = min(strategy_r2s, key=strategy_r2s.get) if strategy_r2s else "N/A"
        
        # Validate r2_scores and filter out extremes
        r2_scores = [r2 for r2 in r2_scores if not (np.isinf(r2) or np.isnan(r2) or r2 < -100)]
        
        # Store result
        result = {
            "model": model,
            "n_predictions": valid_mask.sum(),
            "r2_mean": overall_r2,
            "r2_std": np.std(r2_scores) if r2_scores else np.nan,
            "rmse_mean": overall_rmse,
            "rmse_std": np.std(rmse_scores) if rmse_scores else np.nan,
            "corr_mean": overall_corr,
            "corr_std": np.std(corr_scores) if corr_scores else np.nan,
            "long_short_mean": overall_port["long_short_mean"],
            "long_short_std": np.std(long_short_rets) if long_short_rets else np.nan,
            "best_cv_strategy": best_strategy,
            "worst_cv_strategy": worst_strategy,
        }
        all_results.append(result)
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(all_results)
    
    # Sort by R² (descending)
    summary_df = summary_df.sort_values("r2_mean", ascending=False).reset_index(drop=True)
    summary_df.index = summary_df.index + 1  # 1-indexed ranking
    
    # Print formatted table
    print(f"{'Rank':<5} {'Model':<20} {'R²':<10} {'RMSE':<10} {'Corr':<10} {'L/S Return':<12} {'Consistency':<15}")
    print("-" * 92)
    
    for idx, row in summary_df.iterrows():
        # Handle NaN values in display
        r2_val = f"{row['r2_mean']:>8.4f}" if pd.notna(row['r2_mean']) else "   N/A  "
        rmse_val = f"{row['rmse_mean']:>8.4f}" if pd.notna(row['rmse_mean']) else "   N/A  "
        corr_val = f"{row['corr_mean']:>8.4f}" if pd.notna(row['corr_mean']) else "   N/A  "
        ls_val = f"{row['long_short_mean']:>10.4f}" if pd.notna(row['long_short_mean']) else "    N/A   "
        
        # Determine consistency
        if pd.isna(row["r2_std"]) or pd.isna(row["r2_mean"]):
            consistency = "N/A"
        else:
            consistency = "High" if row["r2_std"] < abs(row["r2_mean"]) * 0.3 else "Medium" if row["r2_std"] < abs(row["r2_mean"]) * 0.6 else "Low"
        
        print(f"{idx:<5} {row['model']:<20} {r2_val}  {rmse_val}  {corr_val}  {ls_val}  {consistency:<15}")
    
    print("\n" + "="*92)
    print(f"\nMetrics Legend:")
    print(f"  R²: Coefficient of determination (higher is better, 1.0 is perfect)")
    print(f"  RMSE: Root mean squared error (lower is better)")
    print(f"  Corr: Pearson correlation between predictions and realized returns")
    print(f"  L/S Return: Long-short portfolio mean return (long top 10%, short bottom 10%)")
    print(f"  Consistency: Based on R² standard deviation across folds (lower std = higher consistency)")
    print(f"\nFull statistics saved to: {output_file if output_file else 'Not saved'}")
    print("="*92 + "\n")
    
    # Save to CSV if requested
    if output_file:
        summary_df.to_csv(output_file, index=False)
        print(f"Summary saved to: {output_file}\n")
    
    return summary_df


def generate_feature_importance_summary(feature_importance_df: pd.DataFrame,
                                        output_file: Optional[str] = None) -> pd.DataFrame:
    """
    Aggregate feature importances across all models, CV strategies, and folds.
    
    Args:
        feature_importance_df: Long-form DataFrame collected during CV
        output_file: Optional CSV path to persist the ranking
    
    Returns:
        DataFrame ranked by importance share with cumulative contribution.
    """
    if feature_importance_df is None or feature_importance_df.empty:
        print("No feature importance data available to summarize.")
        return pd.DataFrame()
    
    df = feature_importance_df.copy()
    df["importance"] = df["importance"].fillna(0.0)
    df["fold_weight"] = df.get("fold_weight", 1).fillna(1)
    df["weighted_importance"] = df["importance"] * df["fold_weight"]
    
    agg = df.groupby("feature").agg(
        mean_importance=("importance", "mean"),
        std_importance=("importance", "std"),
        weighted_importance=("weighted_importance", "sum"),
        n_models=("model", "nunique"),
        n_cv_strategies=("cv_strategy", "nunique"),
        n_folds=("fold_name", "nunique"),
    )
    
    total_weight = agg["weighted_importance"].sum()
    if total_weight > 0:
        agg["importance_share"] = agg["weighted_importance"] / total_weight
        agg = agg.sort_values(["importance_share", "mean_importance"], ascending=False)
        agg["cumulative_share"] = agg["importance_share"].cumsum()
    else:
        agg["importance_share"] = np.nan
        agg["cumulative_share"] = np.nan
        agg = agg.sort_values("mean_importance", ascending=False)
    
    model_lists = df.groupby("feature")["model"].agg(lambda s: ", ".join(sorted(s.unique())))
    strategy_lists = df.groupby("feature")["cv_strategy"].agg(lambda s: ", ".join(sorted(s.unique())))
    agg["models"] = model_lists
    agg["cv_strategies"] = strategy_lists
    
    agg = agg.reset_index()
    
    print(f"\n{'='*80}")
    print("FEATURE IMPORTANCE SUMMARY")
    print(f"{'='*80}")
    display_cols = ["feature", "importance_share", "cumulative_share", "mean_importance", "std_importance", "n_models", "n_cv_strategies", "n_folds"]
    print(agg[display_cols].head(30))
    print(f"\nTop feature cumulative share: {agg['importance_share'].head(1).sum():.3f}")
    print(f"Coverage: {int(agg['n_models'].max())} models, {int(agg['n_cv_strategies'].max())} strategies\n")
    
    if output_file:
        agg.to_csv(output_file, index=False)
        print(f"Feature importance summary saved to: {output_file}")
    
    return agg


def interpret_linear_model(model, feature_names: List[str]) -> pd.DataFrame:
    """
    Extract standardized coefficients from a fitted linear model.
    """
    if hasattr(model, "coef_"):
        coefs = model.coef_
    elif hasattr(model, "named_steps") and "model" in model.named_steps:
        coefs = model.named_steps["model"].coef_
    else:
        raise ValueError("Model does not expose coefficients.")

    return pd.DataFrame({
        "feature": feature_names,
        "coef": coefs
    }).sort_values("coef", ascending=False)


def permutation_importance_summary(model, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    """
    Compute permutation importance for tree-based models (or any sklearn estimator).
    """
    r = permutation_importance(model, X, y, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": r.importances_mean,
        "importance_std": r.importances_std
    }).sort_values("importance_mean", ascending=False)
    return imp_df


# ---------------------- INTEGRATED WORKFLOW FUNCTIONS ----------------------- #

def get_incomplete_tickers(edgar_db_path: str = str(EDGAR_DB_PATH), 
                          framework_db_path: str = DB_PATH,
                          min_fundamentals: int = MIN_FUNDAMENTALS_PER_TICKER,
                          universe: Optional[List[str]] = None) -> List[str]:
    """
    Identify tickers that need more fundamentals data.
    If universe is specified, checks which universe tickers have insufficient fundamentals.
    Returns list of tickers that should be processed with EDGAR pipeline.
    """
    try:
        # If no universe specified, check all tickers in EDGAR DB
        if universe is None:
            conn_edgar = sqlite3.connect(edgar_db_path)
            cursor = conn_edgar.cursor()
            
            # Get all unique tickers in fundamentals table
            cursor.execute("SELECT DISTINCT ticker FROM fundamentals")
            all_tickers = [row[0] for row in cursor.fetchall()]
            
            incomplete_tickers = []
            
            for ticker in all_tickers:
                # Count fundamentals for each ticker
                cursor.execute(
                    "SELECT COUNT(*) FROM fundamentals WHERE ticker = ?",
                    (ticker,)
                )
                count = cursor.fetchone()[0]
                
                # Check for report type diversity
                cursor.execute(
                    "SELECT COUNT(DISTINCT form_type) FROM fundamentals WHERE ticker = ?",
                    (ticker,)
                )
                form_type_count = cursor.fetchone()[0]
                
                # Ticker is incomplete if it doesn't meet quantity or diversity requirements
                if count < min_fundamentals or form_type_count < 2:
                    incomplete_tickers.append({
                        "ticker": ticker,
                        "num_fundamentals": count,
                        "report_types": form_type_count
                    })
            
            conn_edgar.close()
            
            if incomplete_tickers:
                print(f"\nFound {len(incomplete_tickers)} tickers needing more fundamentals:")
                for item in incomplete_tickers:
                    print(f"  {item['ticker']}: {item['num_fundamentals']} records, {item['report_types']} report types")
                return [item["ticker"] for item in incomplete_tickers]
            else:
                print(f"\nAll tickers in fundamentals.db meet minimum requirements ({min_fundamentals} records, 2+ report types)")
                return []
        
        # If universe specified, check which universe tickers have insufficient fundamentals
        else:
            conn_edgar = sqlite3.connect(edgar_db_path)
            cursor = conn_edgar.cursor()
            
            incomplete_tickers = []
            
            for ticker in universe:
                # Count fundamentals for this ticker
                cursor.execute(
                    "SELECT COUNT(*) FROM fundamentals WHERE ticker = ?",
                    (ticker,)
                )
                count = cursor.fetchone()[0]
                
                # Check for report type diversity
                cursor.execute(
                    "SELECT COUNT(DISTINCT form_type) FROM fundamentals WHERE ticker = ?",
                    (ticker,)
                )
                form_type_count = cursor.fetchone()[0]
                
                # Ticker is incomplete if:
                # 1. It has no fundamentals at all, OR
                # 2. It has fundamentals but doesn't meet quantity/diversity requirements
                if count == 0:
                    incomplete_tickers.append({
                        "ticker": ticker,
                        "num_fundamentals": 0,
                        "report_types": 0,
                        "reason": "No fundamentals in EDGAR DB"
                    })
                elif count < min_fundamentals or form_type_count < 2:
                    incomplete_tickers.append({
                        "ticker": ticker,
                        "num_fundamentals": count,
                        "report_types": form_type_count,
                        "reason": "Insufficient fundamentals"
                    })
            
            conn_edgar.close()
            
            if incomplete_tickers:
                print(f"\nFound {len(incomplete_tickers)}/{len(universe)} tickers needing more fundamentals:")
                for item in incomplete_tickers:
                    print(f"  {item['ticker']}: {item['num_fundamentals']} records, {item['report_types']} report types - {item['reason']}")
                return [item["ticker"] for item in incomplete_tickers]
            else:
                print(f"\nAll {len(universe)} universe tickers have sufficient fundamentals (>= {min_fundamentals} records, 2+ report types)")
                return []
    
    except Exception as e:
        print(f"Error checking ticker completeness: {e}")
        return []


def validate_universe_data(db_path: str = DB_PATH, 
                           universe: Optional[List[str]] = None) -> bool:
    """
    Validate that the analysis database contains only tickers from the specified universe.
    Removes any data for tickers not in the universe.
    
    Args:
        db_path: Path to analysis database
        universe: List of allowed tickers (if None, validation is skipped)
    
    Returns:
        bool: True if validation passed or no universe specified
    """
    if universe is None:
        return True
    
    universe_set = set(universe)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    print("\n[Validation] Checking for data outside universe...")
    
    tables_with_tickers = ["companies", "prices", "fundamentals", "labels", "features"]
    extra_data_found = False
    
    for table in tables_with_tickers:
        try:
            # Check if table exists
            cursor.execute(f"SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,))
            if not cursor.fetchone():
                continue
            
            # Get tickers in this table
            cursor.execute(f"SELECT DISTINCT ticker FROM {table}")
            tickers_in_table = [row[0] for row in cursor.fetchall()]
            
            # Find tickers outside universe
            tickers_outside_universe = [t for t in tickers_in_table if t not in universe_set]
            
            if tickers_outside_universe:
                print(f"  WARNING: Found {len(tickers_outside_universe)} tickers outside universe in {table}:")
                print(f"    {', '.join(tickers_outside_universe[:5])}" + 
                      (f"... and {len(tickers_outside_universe)-5} more" if len(tickers_outside_universe) > 5 else ""))
                
                # Delete data for tickers outside universe
                placeholders = ",".join("?" * len(tickers_outside_universe))
                delete_query = f"DELETE FROM {table} WHERE ticker IN ({placeholders})"
                cursor.execute(delete_query, tickers_outside_universe)
                print(f"    Deleted {cursor.rowcount} rows from {table}")
                extra_data_found = True
        
        except Exception as e:
            print(f"  Error checking {table}: {e}")
    
    if extra_data_found:
        print("  Cleaned up data outside universe")
        conn.commit()
    else:
        print("  OK: No data outside universe found")
    
    conn.close()
    return True


def print_database_summary(db_path: str = DB_PATH, universe: Optional[List[str]] = None):
    """
    Print a summary of the analysis database contents.
    
    Args:
        db_path: Path to analysis database
        universe: Universe of tickers (for reference in output)
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    print("\n" + "="*70)
    print("DATABASE SUMMARY")
    print("="*70)
    
    if universe is not None:
        print(f"\nUniverse size: {len(universe)} tickers")
        print(f"Universe: {', '.join(universe[:5])}" + 
              (f"... and {len(universe)-5} more" if len(universe) > 5 else ""))
    
    print("\nTable contents:")
    
    tables = ["companies", "prices", "fundamentals", "labels", "features"]
    
    for table in tables:
        try:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            count = cursor.fetchone()[0]
            
            cursor.execute(f"SELECT COUNT(DISTINCT ticker) FROM {table}")
            ticker_count = cursor.fetchone()[0]
            
            # Get distinct ticker list
            cursor.execute(f"SELECT DISTINCT ticker FROM {table} ORDER BY ticker")
            tickers = [row[0] for row in cursor.fetchall()]
            
            print(f"\n  {table.upper()}:")
            print(f"    Total rows: {count}")
            print(f"    Unique tickers: {ticker_count}")
            if tickers:
                print(f"    Tickers: {', '.join(tickers)}")
        except Exception as e:
            print(f"  {table.upper()}: (error - {e})")
    
    conn.close()
    print("\n" + "="*70)


def assign_sector_industry_from_yfinance(db_path: str = DB_PATH):
    """
    Find companies in the database without sector/industry and fetch them from yfinance.
    Updates the companies table with missing sector and industry data.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Find companies with missing sector or industry
    cursor.execute("""
        SELECT DISTINCT ticker FROM companies 
        WHERE sector IS NULL OR industry IS NULL OR sector = '' OR industry = ''
    """)
    
    incomplete_companies = [row[0] for row in cursor.fetchall()]
    
    if not incomplete_companies:
        print("\nAll companies have sector and industry data.")
        conn.close()
        return
    
    print(f"\nFetching sector/industry for {len(incomplete_companies)} companies from yfinance:")
    
    updated_count = 0
    failed_tickers = []
    
    for ticker in incomplete_companies:
        try:
            print(f"  Processing {ticker}...", end=" ")
            meta = fetch_company_metadata(ticker)
            
            sector = meta.get("sector") or None
            industry = meta.get("industry") or None
            
            # Update only if we got data from yfinance
            if sector or industry:
                update_query = "UPDATE companies SET "
                params = []
                updates = []
                
                if sector:
                    updates.append("sector = ?")
                    params.append(sector)
                
                if industry:
                    updates.append("industry = ?")
                    params.append(industry)
                
                if updates:
                    update_query += ", ".join(updates) + " WHERE ticker = ?"
                    params.append(ticker)
                    cursor.execute(update_query, params)
                    print(f"  {ticker}: ✓ ({sector}, {industry})")
                    updated_count += 1
                else:
                    print(f"  {ticker}: (no data from yfinance)")
            else:
                print(f"  {ticker}: (no data from yfinance)")
                failed_tickers.append(ticker)
        
        except Exception as e:
            print(f"  {ticker}: (error: {str(e)[:50]})")
            failed_tickers.append(ticker)
    
    conn.commit()
    conn.close()
    
    print(f"\nUpdated {updated_count}/{len(incomplete_companies)} companies")
    if failed_tickers:
        print(f"Failed to update: {', '.join(failed_tickers)}")

def import_integrated_data(edgar_db_path: str = str(EDGAR_DB_PATH),
                          framework_db_path: str = DB_PATH,
                          start_date: str = "2005-01-01",
                          universe: Optional[List[str]] = None):
    """
    Import fundamentals from EDGAR DB to framework DB, then import prices and labels.
    This is the main data integration point.
    
    Steps:
    1. Verify fundamentals exist in EDGAR DB
    2. Import fundamentals for universe tickers to framework DB
    3. Check which tickers have incomplete fundamentals
    4. Import price history for tickers with fundamentals
    5. Compute and import labels (forward returns)
    6. Ensure sector/industry is assigned
    
    Args:
        edgar_db_path: Path to EDGAR fundamentals database
        framework_db_path: Path to analysis database
        start_date: Start date for price history
        universe: List of tickers to import (if None, imports all tickers in EDGAR DB)
    """
    print("\n" + "="*70)
    print("INTEGRATED DATA IMPORT")
    print("="*70)
    
    # Initialize framework database
    print("\n[Step 1] Initializing framework database...")
    init_db(framework_db_path)
    
    # Determine which tickers to process
    # If universe is specified, we'll process all universe tickers (even if they don't have fundamentals in EDGAR)
    # If no universe specified, we process all tickers that have fundamentals in EDGAR
    
    try:
        conn_edgar = sqlite3.connect(edgar_db_path)
        cursor = conn_edgar.cursor()
        cursor.execute("SELECT COUNT(*) FROM fundamentals")
        fund_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(DISTINCT ticker) FROM fundamentals")
        ticker_count = cursor.fetchone()[0]
        
        print(f"  Found {fund_count} fundamental records for {ticker_count} tickers in EDGAR DB")
        
        # Get list of tickers with fundamentals
        cursor.execute("SELECT DISTINCT ticker FROM fundamentals ORDER BY ticker")
        all_tickers_with_fundamentals = [row[0] for row in cursor.fetchall()]
        
        # Determine tickers to process
        if universe is not None:
            # Use universe as the main list (even if some don't have fundamentals)
            tickers_to_process = list(universe)
            tickers_with_fundamentals = [t for t in all_tickers_with_fundamentals if t in set(universe)]
            tickers_without_fundamentals = [t for t in universe if t not in all_tickers_with_fundamentals]
            
            if tickers_without_fundamentals:
                print(f"  WARNING: {len(tickers_without_fundamentals)} tickers in universe have NO fundamentals in EDGAR DB:")
                print(f"    {', '.join(tickers_without_fundamentals)}")
                print(f"    Will attempt to import price data for these tickers from yfinance")
            
            print(f"  Processing {len(tickers_to_process)}/{len(universe)} universe tickers")
            print(f"    With fundamentals: {len(tickers_with_fundamentals)}")
            print(f"    Without fundamentals (prices only): {len(tickers_without_fundamentals)}")
        else:
            # No universe specified - process all tickers with fundamentals
            if fund_count == 0:
                print("No fundamentals found in EDGAR database and no universe specified!")
                conn_edgar.close()
                return False
            
            tickers_to_process = all_tickers_with_fundamentals
            tickers_with_fundamentals = all_tickers_with_fundamentals
            tickers_without_fundamentals = []
            print(f"  No universe filter applied - processing all {len(tickers_to_process)} tickers with fundamentals")
        
        conn_edgar.close()
        
        if not tickers_to_process:
            print("ERROR: No tickers to process!")
            return False
        
        print(f"  Tickers to process: {', '.join(tickers_to_process)}")
    
    except Exception as e:
        print(f"ERROR: Could not verify EDGAR database: {e}")
        return False
    
    # Step 2: Copy fundamentals from EDGAR DB to framework DB (only for tickers with fundamentals)
    print("\n[Step 2] Importing fundamentals from EDGAR database...")
    
    if tickers_with_fundamentals:
        try:
            conn_edgar = sqlite3.connect(edgar_db_path)
            conn_framework = sqlite3.connect(framework_db_path)
            
            # Check which columns exist in the EDGAR database
            cursor = conn_edgar.cursor()
            cursor.execute("PRAGMA table_info(fundamentals)")
            edgar_columns = {row[1] for row in cursor.fetchall()}
            
            # Define all columns we want to import (with fallbacks for missing ones)
            columns_to_import = [
                "ticker", "form_type", "fiscal_year", "fiscal_period", "fiscal_end_date",
                "as_of_date", "revenue", "net_income", "total_assets", "total_liabilities",
                "equity", "operating_cf", "free_cashflow", "current_assets",
                "current_liabilities", "capex", "shares_outstanding", "gross_profit",
                "operating_income", "ebitda", "debt", "cash", "data_source"
            ]
            
            # Only include columns that exist in EDGAR database
            available_columns = [col for col in columns_to_import if col in edgar_columns]
            
            # Add a default 'data_source' column if it doesn't exist
            if "data_source" not in available_columns:
                available_columns.append("'edgar' AS data_source")
            
            # Build SELECT statement to get fundamentals for tickers with fundamentals
            columns_str = ", ".join(available_columns)
            
            # Create a WHERE clause with universe tickers that have fundamentals
            placeholders = ",".join("?" * len(tickers_with_fundamentals))
            query = f"SELECT {columns_str} FROM fundamentals WHERE ticker IN ({placeholders})"
            
            # Get fundamentals from EDGAR database
            fundamentals_df = pd.read_sql(query, conn_edgar, params=tickers_with_fundamentals)
            conn_edgar.close()
            
            if not fundamentals_df.empty:
                # Remove duplicates based on the primary key (ticker, fiscal_end_date)
                fundamentals_df = fundamentals_df.drop_duplicates(subset=["ticker", "fiscal_end_date"], keep="first")
                
                # Use replace mode to import all fundamentals
                fundamentals_df.to_sql("fundamentals", conn_framework, if_exists="replace", index=False)
                
                print(f"  Imported {len(fundamentals_df)} fundamental records")
                print(f"  Tickers with fundamentals: {len(fundamentals_df['ticker'].unique())}")
            else:
                print("  No fundamentals found for universe tickers in EDGAR DB")
            
            conn_framework.close()
        
        except Exception as e:
            print(f"ERROR: Could not import fundamentals from EDGAR DB: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print("  Skipping fundamentals import (no tickers with fundamentals in universe)")
    
    # Step 3: Ingest prices and company metadata for ALL tickers in universe
    print("\n[Step 3] Ingesting ticker data (prices and metadata for all universe tickers)...")
    successful_tickers = []
    failed_tickers = []
    
    for ticker in tickers_to_process:
        try:
            result = ingest_ticker(ticker, start=start_date, db_path=framework_db_path, 
                                 skip_if_complete=False)
            if result:
                successful_tickers.append(ticker)
        except Exception as e:
            print(f"  ERROR ingesting {ticker}: {e}")
            failed_tickers.append(ticker)
    
    if not successful_tickers:
        print("ERROR: No tickers were successfully ingested!")
        return False
    
    print(f"  Successfully ingested {len(successful_tickers)}/{len(tickers_to_process)} tickers")
    if failed_tickers:
        print(f"  Failed tickers: {', '.join(failed_tickers)}")
    
    # Step 4: Validate that data was actually imported
    print("\n[Step 4] Validating imported data...")
    try:
        conn = sqlite3.connect(framework_db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM fundamentals")
        imported_funds = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(DISTINCT ticker) FROM fundamentals")
        imported_fund_tickers = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM prices")
        price_records = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(DISTINCT ticker) FROM prices")
        price_tickers = cursor.fetchone()[0]
        
        conn.close()
        
        print(f"  Fundamentals: {imported_funds} records, {imported_fund_tickers} tickers")
        print(f"  Prices: {price_records} records, {price_tickers} tickers")
        
        if price_records == 0:
            print("ERROR: No price data was imported!")
            return False
    
    except Exception as e:
        print(f"ERROR: Could not validate imported data: {e}")
        return False
    
    # Step 5: Assign sector/industry to companies without them
    print("\n[Step 5] Assigning sector/industry from yfinance...")
    assign_sector_industry_from_yfinance(framework_db_path)
    
    # Step 6: Compute labels
    print("\n[Step 6] Computing labels (forward returns)...")
    create_labels_table(framework_db_path)
    
    # Step 7: Compute features
    print("\n[Step 7] Computing engineered features...")
    compute_features(framework_db_path)
    
    # Step 8: Create quarterly features with macro
    print("\n[Step 8] Creating quarterly feature snapshots...")
    create_features_full_quarterly(framework_db_path)
    
    print("\n[Step 9] Attaching S&P 500 macro features...")
    attach_sp500_macro_to_features(framework_db_path)
    
    print("\n" + "="*70)
    print("DATA IMPORT COMPLETE")
    print("="*70)
    
    # Print final summary
    conn = sqlite3.connect(framework_db_path)
    cursor = conn.cursor()
    
    print("\nFinal data summary:")
    for table in ["companies", "prices", "fundamentals", "labels", "features"]:
        try:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            count = cursor.fetchone()[0]
            
            # Also check distinct tickers for some tables
            if table in ["companies", "prices", "fundamentals", "labels", "features"]:
                cursor.execute(f"SELECT COUNT(DISTINCT ticker) FROM {table}")
                ticker_count = cursor.fetchone()[0]
                print(f"  {table.upper()}: {count} rows, {ticker_count} tickers")
            else:
                print(f"  {table.upper()}: {count} rows")
        except:
            pass
    
    conn.close()
    
    return True


def main_workflow(universe: List[str],
                 edgar_db_path: str = str(EDGAR_DB_PATH),
                 framework_db_path: str = DB_PATH,
                 limit_10k: Optional[int] = None,
                 limit_10q: Optional[int] = None,
                 start_date: str = "2005-01-01",
                 horizon: str = "6m"):
    """
    Main orchestration function that manages the complete workflow:
    
    1. Import fundamentals from EDGAR database for universe tickers only
    2. Check which tickers need more fundamentals
    3. Call EDGAR pipeline for incomplete tickers (if reprocess_incomplete=True)
    4. Re-import updated fundamentals for universe tickers
    5. Import prices, labels, and other data for universe tickers only
    6. Validate no data exists outside the universe
    7. Run comprehensive analysis
    
    Args:
        universe: List of tickers to process (REQUIRED)
        edgar_db_path: Path to EDGAR fundamentals database
        framework_db_path: Path to framework analysis database (separate from EDGAR)
        reprocess_incomplete: If True, re-run EDGAR pipeline for incomplete tickers
        limit_10k: Max 10-K filings to fetch per ticker (None = all)
        limit_10q: Max 10-Q filings to fetch per ticker (None = all)
        start_date: Start date for price history
    """
    # Enable GPU acceleration if available
    enable_gpu(verbose=True)
    
    print("\n" + "="*80)
    print("INTEGRATED EQUITY RESEARCH PIPELINE")
    print("="*80)
    
    print(f"\nUniverse: {len(universe)} tickers")
    print(f"  {', '.join(universe)}")
    
    # Import edgar_pipeline module
    try:
        import sys
        edgar_module_path = str(Path(__file__).parent / "scrape_fundamentals")
        if edgar_module_path not in sys.path:
            sys.path.insert(0, edgar_module_path)
        from edgar_pipeline import run_pipeline
    except ImportError as e:
        print(f"ERROR: Could not import EDGAR pipeline: {e}")
        return False
    
    # Step 1: Run EDGAR pipeline for ALL universe tickers to fetch fundamentals
    print("\n" + "-"*80)
    print("STEP 1: FETCHING FUNDAMENTALS FROM SEC WITH EDGAR PIPELINE")
    print("-"*80)
    
    print(f"\nRunning EDGAR pipeline for all {len(universe)} universe tickers")
    print(f"  Tickers: {', '.join(universe)}")
    print(f"  Limits: 10-K={limit_10k or 'all'}, 10-Q={limit_10q or 'all'}")
    
    try:
        pipeline_success = run_pipeline(
            tickers=universe,
            limit_10k=limit_10k,
            limit_10q=limit_10q,
            skip_if_complete=True  # Skip if already fetched, but still process new ones
        )
        
        if pipeline_success:
            print("\nEDGAR pipeline completed successfully!")
        else:
            print("\nWARNING: EDGAR pipeline had issues, but continuing with available data...")
    
    except Exception as e:
        print(f"\nWARNING: EDGAR pipeline failed with error: {e}")
        print("Continuing with existing fundamentals data...")
    
    # Step 2: Import fundamentals from EDGAR database (universe tickers only)
    print("\n" + "-"*80)
    print("STEP 2: IMPORTING FUNDAMENTALS TO ANALYSIS DATABASE")
    print("-"*80)
    
    print("\nImporting fundamentals from EDGAR database (universe tickers only)...")
    import_success = import_integrated_data(edgar_db_path, framework_db_path, start_date, universe=universe)
    
    if not import_success:
        print("\nERROR: Initial data import failed!")
        return False
    
    # Step 3: Validate data integrity
    print("\n" + "-"*80)
    print("STEP 3: VALIDATING DATA INTEGRITY")
    print("-"*80)
    
    # Check if we have sufficient fundamentals after EDGAR pipeline
    print("\nChecking fundamentals completeness for universe tickers...")
    incomplete_tickers = get_incomplete_tickers(
        edgar_db_path, 
        framework_db_path,
        min_fundamentals=MIN_FUNDAMENTALS_PER_TICKER,
        universe=universe
    )
    
    if incomplete_tickers:
        print(f"\nWARNING: {len(incomplete_tickers)} universe tickers still have insufficient fundamentals:")
        print(f"  {', '.join(incomplete_tickers)}")
        print("These tickers will be processed with prices only (no fundamentals for features)")
    
    # Validate universe data integrity
    validate_universe_data(framework_db_path, universe=universe)
    print_database_summary(framework_db_path, universe=universe)

    initialize_enhanced_features(framework_db_path)
    
    # Step 4: Run analysis
    print("\n" + "-"*80)
    print("STEP 4: RUNNING COMPREHENSIVE ANALYSIS")
    print("-"*80)
    
    try:
        # Validate data availability before running CV
        conn = sqlite3.connect(framework_db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM labels;")
        labels_count = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM features;")
        features_count = cursor.fetchone()[0]
        
        conn.close()
        
        print(f"\nData validation:")
        print(f"  Labels: {labels_count} rows")
        print(f"  Features: {features_count} rows")
        
        if labels_count == 0 or features_count == 0:
            print("\nWARNING: Insufficient data for modeling")
            print("  - Skipping comprehensive analysis")
            return True  # Still return True since import was successful
        
        # Run comprehensive cross-validation
        print("\nRunning comprehensive iterative cross-validation...")
        
        
        # Disable PCA for very small datasets - it's slower and causes hangs with GridSearchCV
        use_pca_strategy = False if labels_count < 100 else True
        print(f"  Using PCA: {use_pca_strategy} (labels_count={labels_count})")
        
        cv_results, feature_importances = run_all_cv_strategies(
            framework_db_path,
            horizon_key=horizon,
            use_standardized=True,
            use_pca=use_pca_strategy,
            collect_feature_importance=True,
            importance_n_repeats=3
        )
        
        # Generate comprehensive model performance summary
        summary_file = f"model_performance_summary_{horizon}.csv"
        summary_df = generate_model_performance_summary(
            cv_results=cv_results,
            horizon_key=horizon,
            output_file=summary_file
        )
        
        fi_summary_file = f"feature_importance_summary_{horizon}.csv"
        generate_feature_importance_summary(
            feature_importance_df=feature_importances,
            output_file=fi_summary_file
        )
        
        return True
    
    except Exception as e:
        print(f"\nWARNING: Analysis step failed: {e}")
        print("But data import was successful!")
        return True



def workflow_without_edgar(universe: List[str],
                 edgar_db_path: str = str(EDGAR_DB_PATH),
                 framework_db_path: str = DB_PATH,
                 limit_10k: Optional[int] = None,
                 limit_10q: Optional[int] = None,
                 start_date: str = "2005-01-01",
                 horizon: str = "6m"):
    """
    Main orchestration function that manages the complete workflow:
    
    1. Import fundamentals from EDGAR database for universe tickers only
    2. Check which tickers need more fundamentals
    3. Call EDGAR pipeline for incomplete tickers (if reprocess_incomplete=True)
    4. Re-import updated fundamentals for universe tickers
    5. Import prices, labels, and other data for universe tickers only
    6. Validate no data exists outside the universe
    7. Run comprehensive analysis
    
    Args:
        universe: List of tickers to process (REQUIRED)
        edgar_db_path: Path to EDGAR fundamentals database
        framework_db_path: Path to framework analysis database (separate from EDGAR)
        reprocess_incomplete: If True, re-run EDGAR pipeline for incomplete tickers
        limit_10k: Max 10-K filings to fetch per ticker (None = all)
        limit_10q: Max 10-Q filings to fetch per ticker (None = all)
        start_date: Start date for price history
    """
    # Enable GPU acceleration if available
    enable_gpu(verbose=True)
    
    print("\n" + "="*80)
    print("INTEGRATED EQUITY RESEARCH PIPELINE")
    print("="*80)
    
    print(f"\nUniverse: {len(universe)} tickers")
    print(f"  {', '.join(universe)}")
    
    # Import edgar_pipeline module
    try:
        import sys
        edgar_module_path = str(Path(__file__).parent / "scrape_fundamentals")
        if edgar_module_path not in sys.path:
            sys.path.insert(0, edgar_module_path)
        from edgar_pipeline import run_pipeline
    except ImportError as e:
        print(f"ERROR: Could not import EDGAR pipeline: {e}")
        return False
    
    # Step 1: Run EDGAR pipeline for ALL universe tickers to fetch fundamentals
    print("\n" + "-"*80)
    print("STEP 1: FETCHING FUNDAMENTALS FROM SEC WITH EDGAR PIPELINE")
    print("-"*80)
    
    print(f"\nRunning EDGAR pipeline for all {len(universe)} universe tickers")
    print(f"  Tickers: {', '.join(universe)}")
    print(f"  Limits: 10-K={limit_10k or 'all'}, 10-Q={limit_10q or 'all'}")
    
    # try:
    #     pipeline_success = run_pipeline(
    #         tickers=universe,
    #         limit_10k=limit_10k,
    #         limit_10q=limit_10q,
    #         skip_if_complete=True  # Skip if already fetched, but still process new ones
    #     )
        
    #     if pipeline_success:
    #         print("\nEDGAR pipeline completed successfully!")
    #     else:
    #         print("\nWARNING: EDGAR pipeline had issues, but continuing with available data...")
    
    # except Exception as e:
    #     print(f"\nWARNING: EDGAR pipeline failed with error: {e}")
    #     print("Continuing with existing fundamentals data...")
    
    # Step 2: Import fundamentals from EDGAR database (universe tickers only)
    print("\n" + "-"*80)
    print("STEP 2: IMPORTING FUNDAMENTALS TO ANALYSIS DATABASE")
    print("-"*80)
    
    print("\nImporting fundamentals from EDGAR database (universe tickers only)...")
    import_success = import_integrated_data(edgar_db_path, framework_db_path, start_date, universe=universe)
    
    if not import_success:
        print("\nERROR: Initial data import failed!")
        return False
    
    # Step 3: Validate data integrity
    print("\n" + "-"*80)
    print("STEP 3: VALIDATING DATA INTEGRITY")
    print("-"*80)
    
    # Check if we have sufficient fundamentals after EDGAR pipeline
    print("\nChecking fundamentals completeness for universe tickers...")
    incomplete_tickers = get_incomplete_tickers(
        edgar_db_path, 
        framework_db_path,
        min_fundamentals=MIN_FUNDAMENTALS_PER_TICKER,
        universe=universe
    )
    
    if incomplete_tickers:
        print(f"\nWARNING: {len(incomplete_tickers)} universe tickers still have insufficient fundamentals:")
        print(f"  {', '.join(incomplete_tickers)}")
        print("These tickers will be processed with prices only (no fundamentals for features)")
    
    # Validate universe data integrity
    validate_universe_data(framework_db_path, universe=universe)
    print_database_summary(framework_db_path, universe=universe)

    initialize_enhanced_features(framework_db_path)
    
    # Step 4: Run analysis
    print("\n" + "-"*80)
    print("STEP 4: RUNNING COMPREHENSIVE ANALYSIS")
    print("-"*80)
    
    try:
        # Validate data availability before running CV
        conn = sqlite3.connect(framework_db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM labels;")
        labels_count = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM features;")
        features_count = cursor.fetchone()[0]
        
        conn.close()
        
        print(f"\nData validation:")
        print(f"  Labels: {labels_count} rows")
        print(f"  Features: {features_count} rows")
        
        if labels_count == 0 or features_count == 0:
            print("\nWARNING: Insufficient data for modeling")
            print("  - Skipping comprehensive analysis")
            return True  # Still return True since import was successful
        
        # Run comprehensive cross-validation
        print("\nRunning comprehensive iterative cross-validation...")
        
        
        # Disable PCA for very small datasets - it's slower and causes hangs with GridSearchCV
        use_pca_strategy = False if labels_count < 150 else True
        print(f"  Using PCA: {use_pca_strategy} (labels_count={labels_count})")
        
        cv_results, feature_importances = run_all_cv_strategies(
            framework_db_path,
            horizon_key=horizon,
            use_standardized=True,
            use_pca=use_pca_strategy,
            collect_feature_importance=True,
            importance_n_repeats=3
        )
        
        # Generate comprehensive model performance summary
        summary_file = f"model_performance_summary_{horizon}.csv"
        summary_df = generate_model_performance_summary(
            cv_results=cv_results,
            horizon_key=horizon,
            output_file=summary_file
        )
        
        fi_summary_file = f"feature_importance_summary_{horizon}.csv"
        generate_feature_importance_summary(
            feature_importance_df=feature_importances,
            output_file=fi_summary_file
        )
        
        return True
    
    except Exception as e:
        print(f"\nWARNING: Analysis step failed: {e}")
        print("But data import was successful!")
        return True

def initialize_enhanced_features(db_path: str = DB_PATH):
    """
    Orchestrate the complete enhanced features pipeline:
    
    1. Compute market trends from S&P 500 (general market expectations/regime)
    2. Compute industry-level predictions (aggregated metrics by industry)
    3. Compute earnings quality metrics from fundamentals
    4. Combine all into features_enhanced table
    
    This is a convenience wrapper around:
    - compute_market_trends()
    - compute_industry_predictions()
    - compute_features_enhanced()
    
    Call this after import_integrated_data() and compute_features() are complete.
    
    Args:
        db_path: Path to SQLite database (default: equity_research.db)
    """
    print("\n" + "="*80)
    print("INITIALIZING ENHANCED FEATURES PIPELINE")
    print("="*80)
    print("\n[2/3] Computing industry-level predictions...")
    print("  - Industry median fundamental ratios")
    print("  - Industry momentum over 1m, 3m, 6m horizons")
    print("  - Number of active companies per industry")
    industry_pred = compute_industry_predictions(db_path)
    if industry_pred.empty:
        print("  WARNING: Industry predictions computation returned no data")
    else:
        print(f"  ✓ Computed industry predictions for {industry_pred['industry'].nunique()} industries")
    
    print("\n[3/3] Computing enhanced features table...")
    print("  - Merging with original fundamental features")
    print("  - Computing earnings quality metrics (10 metrics)")
    print("  - Attaching market trends")
    print("  - Attaching industry predictions")
    print("  - Computing relative outperformance metrics")
    compute_features_enhanced(db_path)
    
    print("\n" + "="*80)
    print("ENHANCED FEATURES INITIALIZATION COMPLETE")
    print("="*80)


# ------------------------------ MAIN EXAMPLE -------------------------------- #

# def cleanup(db_path: str = DB_PATH):
#     """Delete the database file and backtest CSV files if they exist."""
#     files_to_delete = [db_path, "backtest_12m_raw.csv", "backtest_12m_pca.csv"]
    
#     for file_path in files_to_delete:
#         if os.path.exists(file_path):
#             try:
#                 os.remove(file_path)
#                 print(f"Deleted: {file_path}")
#             except Exception as e:
#                 print(f"Failed to delete {file_path}: {e}")



if __name__ == "__main__":
    """
    Comprehensive integrated workflow:
    
    1. Define universe of tickers to analyze
    2. Load fundamentals from fundamentals.db for universe tickers only
    3. Check if tickers need more fundamentals
    4. If incomplete, call EDGAR pipeline to fetch more data
    5. Import fundamentals, prices, and labels (universe tickers only)
    6. Validate no data exists outside universe
    7. Assign sector/industry from yfinance to companies without them
    8. Run comprehensive analysis (iterative cross-validation)
    """
    
    try:
        # Initialize GPU acceleration (if available)
        enable_gpu(verbose=True)
        
        # Define your universe of tickers to analyze

        # Source: all stocks listed on NASDAQ, sorted by market cap
        url = "https://stockanalysis.com/list/nasdaq-stocks/"

        # Read tables from the page
        tables = pd.read_html(url) 

        # The first table contains the stock list; there should be a 'Symbol' column
        df = tables[0]

        # Take the top 200 by market cap (the page is already sorted largest -> smallest)
        top_100_symbols = df["Symbol"].head(200).tolist()
        universe = top_100_symbols
        # universe = ["META", "NVDA", "AMD", "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "INTC", "IBM"]
        
        print("\n" + "="*80)
        print("DATA INTEGRITY CHECK")
        print("="*80)
        print(f"\nDefining universe: {', '.join(universe)}")
        print("Only data for these tickers will be imported and analyzed.")
        
        # Run the integrated workflow
        success = workflow_without_edgar(
            universe=universe,
            edgar_db_path=str(EDGAR_DB_PATH),
            framework_db_path=DB_PATH,
            limit_10k=None,              # None = fetch all available, or set to number like 10
            limit_10q=None,              # None = fetch all available, or set to number like 10
            start_date="2005-01-01",
            horizon="36m"
        )
        
        if success:
            print("\n" + "="*80)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*80)
        else:
            print("\n" + "="*80)
            print("PIPELINE FAILED!")
            print("="*80)
    
    except Exception as e:
        print(f"\n{'='*80}")
        print(f"FATAL ERROR: {e}")
        print(f"{'='*80}")
        import traceback
        traceback.print_exc()
