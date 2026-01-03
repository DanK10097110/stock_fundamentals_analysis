# Edgar_Pipeline.py - SEC EDGAR Filing Extraction & Fundamental Data Pipeline

## Overview

`edgar_pipeline.py` is an end-to-end pipeline for downloading SEC EDGAR filings (10-K and 10-Q forms), parsing XBRL documents, and extracting financial metrics into a structured SQLite database. It automates the entire process of collecting, processing, and storing company fundamental data from the SEC.

## Core Components

### 1. Database Schema

#### Three-Table Architecture
The pipeline creates and populates three main tables:

**companies**
- `cik` (PRIMARY KEY): Central Index Key (10-digit, zero-padded)
- `ticker` (UNIQUE): Stock ticker symbol (uppercase)
- `company_name`: Official company name from SEC

**filings**
- `id` (PRIMARY KEY AUTOINCREMENT): Unique filing record ID
- `cik`, `ticker`, `form_type`: Reference to company and filing type (10-K, 10-Q)
- `filing_date`: Date filing was submitted
- `period_end_date`: Fiscal period end date (quarterly or annual)
- `accession_number`: Unique SEC filing identifier
- `local_path`: Directory path to downloaded filing
- `xbrl_path`: Path to XBRL/HTML document within filing
- `created_at`: Timestamp of database insertion

**fundamentals**
- `id`, `cik`, `ticker`, `form_type`: Reference fields
- `fiscal_year`, `fiscal_period` (Q1-Q4, FY): Derived from period_end_date
- `fiscal_end_date`: Period end date
- `as_of_date`: Derived publication date (filing_date + lag)
- **Financial metrics**: revenue, net_income, total_assets, total_liabilities, equity, operating_cf, free_cashflow, current_assets, current_liabilities, capex, shares_outstanding, gross_profit, operating_income, ebitda, debt, cash
- `created_at`: Timestamp of extraction

### 2. Configuration & Setup

```python
DB_PATH = "fundamentals.db"           # Local SQLite database
DATA_DIR = "edgar_data"                # Local directory for filing downloads
LOG_FILE = "edgar_pipeline_logs.txt"   # Comprehensive log file
```

#### Logging System
Dual-mode logging (configurable verbosity):
- **File handler** (DEBUG): Captures all diagnostic information
- **Console handler** (INFO+): Shows only important operational messages
- Custom filter excludes verbose DEBUG logs from console

### 3. Step 1: CIK Mapping & Company Setup

#### CIK Fetching
- **`fetch_cik_map()`**: Retrieves SEC's official company_tickers.json
  - Downloads from SEC.gov API
  - Maps ticker → (CIK, company_name)
  - Returns dictionary with 10,000+ companies
  - Caches mapping in memory for session

#### Company Insertion
- **`upsert_companies(tickers)`**: Inserts companies into database
  - Fetches CIK map for all provided tickers
  - Uses INSERT ON CONFLICT strategy for upsert behavior
  - Handles missing tickers gracefully (logs warnings)
  - Logs successful insertions and failed tickers

### 4. Step 2: Filing Download

#### Filing Retrieval
- **`download_filings_for_ticker(ticker, form_type, limit)`**: Downloads filings from SEC
  - Uses `sec-edgar-downloader` library for robust downloads
  - Downloads both 10-K (annual) and 10-Q (quarterly) forms
  - `limit=None`: Downloads ALL available filings
  - `limit=N`: Downloads last N filings
  - Automatically downloads filing details (HTML/XBRL)
  - Returns list of local filing directories

#### Metadata Extraction
- **`extract_metadata_from_filing_dir(filing_dir)`**: Parses SEC header metadata
  - Reads `full-submission.txt` from downloaded filing
  - Extracts key fields: accession_number, form_type, period_end_date, filing_date, company_name, CIK
  - Parses SEC-HEADER format (pipe-delimited text block)
  - Returns structured metadata dictionary or None if invalid

#### Filing Database Insertion
- **`insert_filings(form_type, filing_dirs)`**: Stores filing metadata
  - Batch inserts filing records into database
  - Links to companies via CIK
  - Stores both local path and XBRL file path
  - Skips invalid/incomplete filings

### 5. Step 3: XBRL Parsing & Metrics Extraction

#### Multi-Method Extraction Strategy
- **`parse_xbrl_metrics(xbrl_path, filing_dir)`**: 
  - Delegates to comprehensive extraction module (`xbrl_extractors.py`)
  - Uses fallback extraction methods for robustness
  - Supports both inline XBRL (HTML) and XML XBRL formats
  - Returns dictionary of extracted metrics or empty dict on failure
  - Logs extraction quality statistics

#### Validation & Quality Control
- **`validate_extracted_metrics(metrics, ticker, fiscal_date)`**: Validates plausibility
  - Checks for completely failed extractions (all None)
  - Detects negative revenue/assets (parsing errors)
  - Flags suspiciously small values (unit errors)
  - Validates accounting equation: Assets = Liabilities + Equity
  - Returns (is_valid, notes) tuple
  - Helps identify problematic extractions

#### Extraction Quality Tracking
- **`EXTRACTION_QUALITY_STATS`**: Global tracking dictionary
  - Counts total files processed
  - Tracks files with revenue, equity, operating cash flow
  - Tracks "complete" extractions (all major metrics present)
- **`update_extraction_stats(metrics)`**: Updates quality tracking
- **`get_extraction_quality_report()`**: Generates summary statistics

#### Fundamentals Insertion
- **`insert_fundamentals_from_filings(lag_days=45, batch_size=50)`**: Batch extraction & insertion
  - Queries unprocessed filings from database
  - Extracts XBRL for each filing (multi-method fallback)
  - Computes free cash flow if not available: FCF ≈ Operating CF - CapEx
  - Computes fiscal_year, fiscal_period from period_end_date
  - Calculates as_of_date: filing_date + lag_days (for look-ahead bias avoidance)
  - Batch inserts for performance (~50 filings per transaction)
  - Progress reporting every 10 filings
  - **`_insert_fundamentals_batch(rows)`**: Helper for batch database insertion

### 6. Database Utilities

#### Connection Management
- **`get_conn()`**: Returns fresh SQLite connection to fundamentals.db
- **`init_db()`**: Creates schema (CREATE TABLE IF NOT EXISTS)

#### Diagnostics & Debugging
- **`print_db_summary()`**: Comprehensive database statistics
  - Row counts per table
  - Sample companies, filings, fundamentals
  - Data quality metrics (% with revenue, net_income, assets, cash flow, etc.)
  - Useful for monitoring pipeline progress

- **`debug_xbrl_file(xbrl_path)`**: Inspects specific XBRL file content
  - Handles both HTML (inline XBRL) and XML formats
  - Lists inline XBRL element types found
  - Samples nonfraction elements with names/values
  - Shows namespace URIs for XML parsing

#### Data Validation
- **`check_ticker_fundamentals_complete(ticker, min_records=10)`**: Checks extraction progress
  - Returns True if ticker already has ≥ min_records fundamentals extracted
  - Used for skip-if-complete logic in orchestrator

### 7. Filing Management & Cleanup

#### Storage Optimization
- **`cleanup_filings_for_ticker(ticker)`**: Deletes filings after extraction
  - Removes filing metadata from database
  - Deletes local filing directories from filesystem
  - Retains extracted fundamentals in database
  - Logs deletion counts for verification

- **`cleanup_all_filings()`**: Cleanup for all tickers
  - Iterates through all unique tickers with filings
  - Calls `cleanup_filings_for_ticker()` for each
  - Reduces disk storage after full pipeline completion

### 8. Orchestrator & Main Pipeline

#### Main Pipeline
- **`run_pipeline(tickers, limit_10k, limit_10q, skip_if_complete)`**:
  - Orchestrates all steps: DB init → companies → downloads → extraction → cleanup
  - Processes tickers in batches (~10 per batch)
  - For each batch:
    1. Downloads 10-K and 10-Q filings
    2. Inserts filing metadata
    3. Extracts XBRL metrics into fundamentals table
    4. Cleans up filing directories (optional)
  - Logs extraction quality report at end
  - Prints final database summary

#### Batch Processing Strategy
- Batches filings to manage memory and progress visibility
- After each batch: extract → store → cleanup
- Prevents disk space explosion with large filing downloads
- Enables incremental progress and error recovery

#### Usage Example
```python
if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL"]
    success = run_pipeline(tickers, limit_10k=10, limit_10q=20, skip_if_complete=True)
```

### 9. Logging Architecture

#### Log Levels & Filtering
- **DEBUG**: Detailed extraction info, metadata parsing, multi-method usage
- **INFO**: Operational milestones (STARTING, COMPLETE, STEP X, database counts)
- **WARNING**: Missing data, non-fatal errors (skipped filings, missing files)
- **ERROR**: Critical failures (DB errors, network failures, invalid data)
- **CRITICAL**: Pipeline-blocking failures

#### Console Output Strategy
- Shows only INFO+ (operational messages)
- Filters out DEBUG logs from console (noisy)
- Custom `ImportantLogsFilter` highlights key keywords (STARTING, COMPLETE, FAILED, etc.)
- File log contains full DEBUG information for diagnostics

## Workflow & Data Flow

### Phase 1: Company Mapping
```
Input: List of tickers (e.g., ["AAPL", "MSFT"])
  ↓
fetch_cik_map() → SEC API for ticker→CIK mapping
  ↓
upsert_companies() → companies table
  ↓
Output: companies table populated with CIK, ticker, company_name
```

### Phase 2: Filing Download
```
Input: Tickers with CIK in database
  ↓
download_filings_for_ticker(ticker, "10-K") → SEC EDGAR downloader
download_filings_for_ticker(ticker, "10-Q") → SEC EDGAR downloader
  ↓
Output: Local directories with filing documents
  ↓
extract_metadata_from_filing_dir() → Parses full-submission.txt
  ↓
insert_filings() → filings table with metadata & XBRL paths
```

### Phase 3: XBRL Extraction
```
Input: filings table with xbrl_path populated
  ↓
insert_fundamentals_from_filings()
  ├─ Query unprocessed filings
  ├─ For each filing:
  │  ├─ parse_xbrl_metrics() → xbrl_extractors module
  │  ├─ Compute free_cashflow, fiscal_period, as_of_date
  │  └─ validate_extracted_metrics()
  ├─ Batch collect extracted records
  └─ _insert_fundamentals_batch() → fundamentals table
  ↓
Output: fundamentals table with financial metrics
```

### Phase 4: Cleanup
```
Input: Extracted fundamentals in database
  ↓
cleanup_all_filings()
  ├─ Delete filings metadata from database
  └─ Delete local filing directories
  ↓
Output: Reduced disk usage, retained fundamentals data
```

## Key Features & Design Patterns

### 1. Robust Multi-Method Extraction
- Uses comprehensive extraction strategy (via xbrl_extractors.py)
- Fallback methods for HTML vs XML XBRL
- Handles missing metrics gracefully (returns partial data)
- Imputes free cashflow when not directly available

### 2. Incremental Processing
- skip_if_complete flag: Avoids re-downloading tickers with ≥10 fundamentals
- Database-driven: Only processes unprocessed filings
- Batch processing: Can resume from failures
- Progress tracking every 10 filings

### 3. Data Quality Validation
- Accounting equation checks (A = L + E)
- Negative value detection (errors or data entry mistakes)
- Unit error detection (suspiciously small values)
- Extraction quality metrics (% with revenue, CF, equity, etc.)

### 4. Look-Ahead Bias Prevention
- as_of_date = filing_date + lag_days (not period_end_date)
- Avoids using fundamentals as if known before filing date
- Lag configurable (default 45 days, median lag before public availability)

### 5. Transparent Logging & Diagnostics
- File log with full DEBUG information
- Console summary showing only important events
- Extraction quality report (completion %)
- Database summary for validation
- debug_xbrl_file() utility for investigating specific files

## Performance Considerations

- **Download speed**: Limited by SEC rate limits (~10-15 requests/min)
- **XBRL parsing**: Most CPU-intensive step (~0.5-2 sec per filing)
- **Batch insertion**: 50 filings/batch balances memory vs DB transaction efficiency
- **Cleanup**: Filesystem operations can be slow for large filing dirs (network drives)

## Dependencies

```python
sqlite3, requests, lxml, sec_edgar_downloader, bs4, logging, pathlib
External: SEC EDGAR public data
Optional: xbrl_extractors (must be in same directory)
```

## Output & Integration

The pipeline produces a fundamentals.db SQLite database that can be used by:
- **framework.py**: Reads fundamentals for feature engineering
- **Analysis scripts**: Direct SQL queries for ad-hoc analysis
- **Backtesting**: Time-series fundamental data aligned with price data

## Error Handling & Recovery

- Network errors: Logs and continues with next ticker
- Invalid XBRL: Logs warning, returns empty metrics
- Missing filings: Gracefully handled with skip logic
- Database errors: Exceptions logged with rollback
- Incomplete extractions: Partial data inserted (NaN for missing fields)

## Example: Running the Full Pipeline

```python
from edgar_pipeline import run_pipeline

# Download and extract for 3 companies, all available filings
tickers = ["AAPL", "MSFT", "GOOG"]
run_pipeline(
    tickers, 
    limit_10k=None,      # All 10-K forms
    limit_10q=None,      # All 10-Q forms
    skip_if_complete=True  # Skip if already have 10+ fundamentals
)

# Outputs:
# - fundamentals.db with companies, filings, fundamentals tables
# - edgar_pipeline_logs.txt with full diagnostic information
# - edgar_data/ directory with downloaded SEC filings (before cleanup)
```

## Troubleshooting

**No data extracted**: Check debug_xbrl_file() output; may indicate different XBRL format
**Incomplete fundamentals**: Check extraction_quality_report(); some metrics may not be in filing
**Network errors**: Retry; SEC occasionally has rate limiting or outages
**Database locked**: Ensure only one instance of pipeline running
**Large disk usage**: Run cleanup_all_filings() to remove filing directories after extraction
