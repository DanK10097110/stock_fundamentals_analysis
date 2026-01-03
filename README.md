# Framework.py - Stock Fundamentals Analysis & ML Framework

## Overview

`framework.py` is a comprehensive Python framework for equity research that integrates fundamental data, price history, feature engineering, and machine learning model development for stock price prediction. It serves as the backbone for multi-horizon stock return forecasting using financial metrics and market data.

## Core Components

### 1. Database Architecture (`init_db()`)

The framework uses SQLite for data persistence across multiple tables:

- **companies**: Company metadata (ticker, CIK, sector, industry, trading dates)
- **prices**: Daily OHLCV data from yfinance
- **fundamentals**: Quarterly financial metrics (revenue, net income, assets, cash flows, etc.)
- **features**: Engineered features computed from fundamentals
- **features_enhanced**: Extended features with earnings quality metrics
- **labels**: Forward-looking stock returns (log returns and alpha vs benchmark)
- **market_trends**: S&P 500 macro indicators and momentum signals
- **industry_predictions**: Industry-level aggregated metrics and momentum

### 2. Data Ingestion

#### Company & Price Fetching
- **`fetch_company_metadata(ticker)`**: Retrieves company info (name, sector, industry) via yfinance
- **`fetch_price_history(ticker, start, end)`**: Downloads daily OHLCV prices
- **`ingest_ticker(ticker, start, db_path, skip_if_complete)`**: Orchestrates full ingestion pipeline for a single ticker

#### Fundamentals Loading
- **`fetch_edgar_fundamentals(ticker)`**: Reads from EDGAR SQLite database
- **`merge_fundamentals_with_priority(ticker)`**: Merges yfinance and EDGAR fundamentals with configurable priority
- **`load_fundamentals_from_new_schema(conn, form_type_filter, use_10q_only)`**: Loads integrated fundamentals schema

### 3. Label Construction (Forward Returns)

#### Forward Return Computation
- **`compute_labels_for_ticker(prices, benchmark_prices, horizons)`**: 
  - Computes log returns at multiple prediction horizons (6m, 12m, 18m, 24m, 36m)
  - Calculates alpha (excess return) vs sector/industry benchmark
  - Uses pre-defined LABEL_HORIZONS (trading days: 126, 252, 378, 504, 756)

#### Benchmark Mapping
- **`resolve_benchmark_ticker(sector, industry)`**: Resolves appropriate sector/industry ETF as benchmark
- **`SECTOR_BENCHMARK_MAP`**: Maps sectors to ETFs (e.g., TECHNOLOGY → XLK, HEALTHCARE → XLV)
- **`create_labels_table(db_path)`**: Populates labels table using rolling-origin cross-validation dates

### 4. Feature Engineering

#### Primary Features
Computed from quarterly fundamentals:
- **Profitability**: `profit_margin` = NI / Revenue
- **Leverage**: `leverage_ratio` = Liabilities / Assets
- **Liquidity**: `current_ratio` = Current Assets / Current Liabilities
- **Growth**: `revenue_growth_yoy`, `asset_growth_yoy` (YoY 4-quarter growth)
- **Investment**: `capex_to_assets` = CapEx / Assets
- **Valuation**: `earnings_yield`, `book_to_price`, `ev_to_ebitda`, `net_debt_to_ebitda`
- **Momentum**: `momentum_12m` = log return over 12 months
- **Crossover**: `profitability_x_momentum`, `valuation_x_solvency`

#### Quality Metrics (Earnings Quality)
- **`compute_earnings_quality_metrics(fundamentals_df)`**: Computes 10 quality-based ratios:
  - `accruals_ratio`: Asset growth minus depreciation (higher = lower quality)
  - `cash_flow_quality`: Operating CF / Net Income (should ~1.0 for quality)
  - `earnings_persistence`: Current NI / Lagged NI
  - `cash_earnings_ratio`: Operating CF / (Operating CF + NI)
  - `operating_leverage`: EBIT growth / Revenue growth
  - `cash_conversion_efficiency`: Operating CF / Revenue
  - `free_cash_flow_to_net_income`: FCF / NI sustainability
  - `ebitda_to_net_income`: Financial leverage proxy
  - `depreciation_to_assets`: Capital intensity

#### Feature Standardization
- **Sector-wise z-scores**: Features are standardized within each sector at each date
- **Imputation**: Missing equity computed from accounting equation (Assets - Liabilities)
- **Temporal outlier removal**: Detects and removes statistical anomalies in time series

#### Main Feature Computation
- **`compute_features(db_path, use_10q_only=True)`**: 
  - Orchestrates full feature engineering pipeline
  - Supports filtering to 10-Q (quarterly) only for consistent frequency
  - Handles look-ahead bias: uses prices from BEFORE as_of_date
  - Creates both raw and standardized (z-score) versions

### 5. Market & Industry Features

#### Market Trends
- **`compute_market_trends(db_path, start_date)`**: Computes S&P 500 macro features
  - Returns over 1d, 1m, 3m, 6m, 12m windows
  - Annualized realized volatility
  - Trend strength (MA-based)
  - Momentum signal composite
  - Market breadth proxy (stress regime indicator)
  - VIX proxy volatility

#### Industry Aggregates
- **`compute_industry_predictions(db_path)`**: Computes industry-level metrics
  - Median fundamental ratios per industry-date
  - Industry momentum over 1m, 3m, 6m horizons
  - Number of active companies per industry

#### S&P 500 Polynomial Trends
- **`compute_sp500_macro_features(start_date, end_date, degree=3)`**: 
  - Fits sine function to log(S&P price) over 20-year rolling window
  - Computes first/second derivatives (drift and acceleration)
  - Derives trend gap (actual vs fitted price)

### 6. Machine Learning Support

#### Utilities
- **`check_ticker_data_completeness(ticker, db_path)`**: Validates sufficient fundamental data
  - Requires ≥ 8 quarterly reports (roughly 2 years)
  - Requires both 10-K and 10-Q filings
  - Returns completeness status and reason

#### ML Models Available
Framework supports scikit-learn models via GridSearchCV with TimeSeriesSplit:
- Linear models: LinearRegression, Ridge, Lasso, ElasticNet
- Tree-based: RandomForest, GradientBoosting, HistGradientBoosting
- Neural: MLPRegressor
- Dimensionality: PCA

#### GPU Acceleration (Optional)
- Imports from `util.gpu_acceleration` if available
- Enables GPU-accelerated tree models when available

### 7. Data Quality & Utilities

#### Data Quality Modules
- **`util.data_quality`**: Missing value imputation, validation, cleaning
- **`util.temporal_outlier_removal`**: Detects and removes statistical anomalies
- **`util.gpu_acceleration`**: GPU acceleration for model training

#### Key Configurations
```python
EDGAR_DB_PATH = "scrape_fundamentals/fundamentals.db"  # Read-only EDGAR source
DB_PATH = "equity_research.db"                          # Main analysis DB
LABEL_HORIZONS = {"6m": 126, "12m": 252, "18m": 378, "24m": 504, "36m": 756}
MIN_TRAIN_YEARS = 3
TEST_WINDOW_DAYS = 252
RANDOM_STATE = 42
MIN_FUNDAMENTALS_PER_TICKER = 8
```

## Workflow Examples

### Basic Data Ingestion
```python
from framework import ingest_ticker, create_labels_table

# Ingest a single ticker
ingest_ticker("AAPL", start="2015-01-01")

# Create forward return labels for all tickers in database
create_labels_table()
```

### Feature Engineering & Model Training
```python
from framework import compute_features
import sqlite3
import pandas as pd

# Compute all features
compute_features(use_10q_only=True)

# Load features and labels for ML training
conn = sqlite3.connect("equity_research.db")
features = pd.read_sql("SELECT * FROM features", conn)
labels = pd.read_sql("SELECT * FROM labels", conn)
```

### Market Trend Analysis
```python
from framework import compute_market_trends, compute_industry_predictions

# Compute macro features
compute_market_trends(start_date="2010-01-01")

# Compute industry aggregates
compute_industry_predictions()
```

## Key Design Decisions

### 1. No Look-Ahead Bias
- Features use prices from BEFORE the as_of_date (2-week lookback for quarterly snapshots)
- Labels compute forward returns starting AFTER as_of_date
- Ensures realistic backtesting scenarios

### 2. Quarterly Snapshots
- Features aligned to quarterly report publication dates (as_of_date)
- Supports both 10-Q (quarterly) and 10-K (annual) filings
- 10-Q-only mode enforces consistent quarterly frequency

### 3. Benchmark-Relative Alpha
- Labels include both absolute returns and alpha vs sector/industry benchmark
- Benchmarks mapped via SECTOR_BENCHMARK_MAP (customizable)
- Falls back to SPY if no specific industry/sector benchmark

### 4. Missing Data Handling
- Equity imputed from accounting equation (Assets - Liabilities)
- Growth metrics only computed where consecutive valid data exists
- Requires minimum core data (Revenue, NI, Assets, Equity) for feature computation

### 5. Standardization
- All raw features have corresponding z-score versions
- Standardization computed sector-wise at each date
- Enables fair comparison across different-sized companies

## Output Tables & Columns

### Features Table
Raw features:
- `profit_margin`, `leverage_ratio`, `current_ratio`
- `revenue_growth_yoy`, `asset_growth_yoy`, `capex_to_assets`
- `earnings_yield`, `book_to_price`, `volatility_6m`
- `ev_to_ebitda`, `net_debt_to_ebitda`, `valuation_x_solvency`
- `roe`, `momentum_12m`, `profitability_x_momentum`

Plus standardized (z-score) versions: `z_*` columns

### Labels Table
- `logret_6m`, `logret_12m`, `logret_18m`, `logret_24m`, `logret_36m`: Forward log returns
- `alpha_6m`, `alpha_12m`, `alpha_18m`, `alpha_24m`, `alpha_36m`: Alpha vs benchmark

## Performance Considerations

- **Quarterly data**: ~4 records per ticker per year (~2-5 years = 8-20 features per ticker)
- **Price data**: Daily records, rolling features computed on-demand
- **Vectorized operations**: Uses pandas/numpy for efficiency
- **Sector standardization**: O(n_sectors × n_features) for z-score computation

## Dependencies

```python
pandas, numpy, sqlite3, sklearn, yfinance, pathlib
Optional: scipy (for polynomial fitting), util modules
```

## Notes

- The framework reads from EDGAR database (`scrape_fundamentals/fundamentals.db`) but stores all analysis in `equity_research.db`
- Feature engineering is incremental: new tickers added without recomputing existing features
- ML models expect features and labels aligned on (ticker, as_of_date)
- Cross-validation uses TimeSeriesSplit to respect temporal ordering
