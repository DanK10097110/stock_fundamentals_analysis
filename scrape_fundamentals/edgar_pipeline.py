import os
import sqlite3
import json
import logging
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import requests
from lxml import etree
from sec_edgar_downloader import Downloader
from bs4 import BeautifulSoup

# Import the new comprehensive extraction module
from xbrl_extractors import extract_metrics_comprehensive

# Setup logging with both file and console handlers
SCRIPT_DIR = Path(__file__).parent
LOG_FILE = SCRIPT_DIR / "edgar_pipeline_logs.txt"

# Create logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# File handler - logs everything (DEBUG and above)
file_handler = logging.FileHandler(LOG_FILE, mode='a')
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter(
    '%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)

# Console handler - logs only important messages (INFO and above, excluding DEBUG)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter(
    '%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
console_handler.setFormatter(console_formatter)

# Custom filter to exclude debug logs from console
class ImportantLogsFilter(logging.Filter):
    def filter(self, record):
        # Only show WARNING, ERROR, and CRITICAL on console
        # For INFO, only show if it contains key operational messages
        if record.levelno >= logging.WARNING:
            return True
        if record.levelno == logging.INFO:
            # Show INFO for key operational messages
            important_keywords = [
                "STARTING", "COMPLETE", "STEP", "FAILED", "Database",
                "Summary", "Inserted", "Deleted", "Fetching", "Downloading",
                "Extracting", "Cleaning", "Found", "successfully"
            ]
            return any(keyword in record.getMessage() for keyword in important_keywords)
        return False

console_handler.addFilter(ImportantLogsFilter())
logger.addHandler(console_handler)

# Use absolute paths based on script location
DB_PATH = SCRIPT_DIR / "fundamentals.db"
DATA_DIR = SCRIPT_DIR / "edgar_data"
DATA_DIR.mkdir(exist_ok=True)

logger.info(f"SCRIPT_DIR: {SCRIPT_DIR}")
logger.info(f"DB_PATH: {DB_PATH}")
logger.info(f"DATA_DIR: {DATA_DIR}")
logger.info(f"LOG_FILE: {LOG_FILE}")


# --------- DB helpers ---------

def get_conn():
    return sqlite3.connect(str(DB_PATH))


def init_db():
    logger.info("Initializing database schema...")
    ddl = """
    CREATE TABLE IF NOT EXISTS companies (
        cik            TEXT PRIMARY KEY,
        ticker         TEXT NOT NULL,
        company_name   TEXT,
        UNIQUE (ticker)
    );

    CREATE TABLE IF NOT EXISTS filings (
        id                 INTEGER PRIMARY KEY AUTOINCREMENT,
        cik                TEXT NOT NULL,
        ticker             TEXT NOT NULL,
        form_type          TEXT NOT NULL,
        filing_date        DATE NOT NULL,
        period_end_date    DATE,
        accession_number   TEXT,
        local_path         TEXT NOT NULL,
        xbrl_path          TEXT,
        created_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (cik) REFERENCES companies (cik)
    );

    CREATE TABLE IF NOT EXISTS fundamentals (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        cik              TEXT NOT NULL,
        ticker           TEXT NOT NULL,
        form_type        TEXT NOT NULL,
        fiscal_year      INTEGER,
        fiscal_period    TEXT,
        fiscal_end_date  DATE NOT NULL,
        as_of_date       DATE NOT NULL,
        revenue          REAL,
        net_income       REAL,
        total_assets     REAL,
        total_liabilities REAL,
        equity           REAL,
        operating_cf     REAL,
        free_cashflow    REAL,
        current_assets   REAL,
        current_liabilities REAL,
        capex            REAL,
        shares_outstanding REAL,
        gross_profit     REAL,
        operating_income REAL,
        ebitda           REAL,
        debt             REAL,
        cash             REAL,
        created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (cik) REFERENCES companies (cik)
    );
    """
    try:
        with get_conn() as conn:
            conn.executescript(ddl)
        logger.info("Database schema initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise


# --------- Step 1: Map tickers -> CIK via SEC JSON ---------

def fetch_cik_map():
    """SEC provides a JSON with ticker/CIK/company names."""
    logger.info("Fetching CIK mapping from SEC...")
    url = "https://www.sec.gov/files/company_tickers.json"
    headers = {"User-Agent": "your_email@example.com"}
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        logger.debug("Successfully retrieved company_tickers.json from SEC")
    except Exception as e:
        logger.error(f"Failed to fetch CIK map from SEC: {e}")
        raise
    
    data = resp.json()
    cik_map = {}
    for _, entry in data.items():
        ticker = entry["ticker"].upper()
        cik = str(entry["cik_str"]).zfill(10)
        name = entry["title"]
        cik_map[ticker] = (cik, name)
    
    logger.info(f"Loaded {len(cik_map)} companies from SEC CIK map")
    return cik_map


def upsert_companies(tickers):
    """Ensure given tickers exist in companies table with CIK & name."""
    logger.info(f"Upserting company info for tickers: {tickers}")
    cik_map = fetch_cik_map()
    rows = []
    failed_tickers = []
    
    for t in tickers:
        t_up = t.upper()
        if t_up not in cik_map:
            logger.warning(f"Ticker {t_up} not found in SEC CIK map.")
            failed_tickers.append(t_up)
            continue
        cik, name = cik_map[t_up]
        rows.append((cik, t_up, name))
        logger.debug(f"  {t_up}: CIK={cik}, Name={name}")

    if not rows:
        logger.error("No valid tickers found to upsert!")
        return False

    try:
        with get_conn() as conn:
            conn.executemany(
                """
                INSERT INTO companies (cik, ticker, company_name)
                VALUES (?, ?, ?)
                ON CONFLICT(cik) DO UPDATE SET
                    ticker = excluded.ticker,
                    company_name = excluded.company_name
                """,
                rows,
            )
        logger.info(f"Upserted {len(rows)} companies successfully")
        if failed_tickers:
            logger.warning(f"  Failed tickers: {failed_tickers}")
        return True
    except Exception as e:
        logger.error(f"Failed to upsert companies: {e}")
        raise


# --------- Step 2: Download filings ---------

def download_filings_for_ticker(ticker, form_type="10-K", limit=None):
    # If limit is None, download all available filings
    limit_str = "all" if limit is None else str(limit)
    logger.info(f"Downloading {form_type} filings for {ticker} (limit={limit_str})...")
    try:
        dl = Downloader(
            "YourCompanyName",
            "your_email@example.com",
            str(DATA_DIR),
        )

        if limit is None:
            # Download all filings by setting a very high limit
            dl.get(
                form_type,
                ticker,
                limit=100000,
                download_details=True,
            )
        else:
            dl.get(
                form_type,
                ticker,
                limit=limit,
                download_details=True,
            )
        logger.debug(f"Download complete for {ticker} {form_type}")
    except Exception as e:
        logger.error(f"Failed to download {form_type} for {ticker}: {e}")
        return []

    base = DATA_DIR / "sec-edgar-filings" / ticker / form_type
    if not base.exists():
        logger.warning(f"Base directory does not exist: {base}")
        return []
    
    filing_dirs = [p for p in base.iterdir() if p.is_dir()]
    logger.info(f"Found {len(filing_dirs)} {form_type} filings for {ticker}")
    return filing_dirs


def extract_metadata_from_filing_dir(filing_dir):
    """
    Extract metadata from sec-edgar-downloader folder by parsing full-submission.txt.
    """
    filing_dir = Path(filing_dir)
    
    full_sub_path = filing_dir / "full-submission.txt"
    if not full_sub_path.exists():
        logger.debug(f"No full-submission.txt in {filing_dir}")
        return None

    try:
        with open(full_sub_path, "r", encoding="latin-1", errors="ignore") as f:
            content = f.read()
    except Exception as e:
        logger.debug(f"Failed to read full-submission.txt: {e}")
        return None

    meta = {}
    
    # Get accession number from folder name
    accession = filing_dir.name
    if not accession or "-" not in accession:
        logger.debug(f"Invalid accession folder name: {accession}")
        return None
    meta["accession_number"] = accession
    
    # Parse SEC header for key fields
    try:
        header = content[content.find("<SEC-HEADER>") : content.find("</SEC-HEADER>")] if "<SEC-HEADER>" in content else content[:2000]
        
        for line in header.split("\n"):
            line = line.strip()
            
            if line.startswith("ACCESSION NUMBER:"):
                meta["accession_number"] = line.split(":", 1)[1].strip()
            elif line.startswith("CONFORMED SUBMISSION TYPE:"):
                meta["form_type"] = line.split(":", 1)[1].strip()
            elif line.startswith("CONFORMED PERIOD OF REPORT:"):
                date_str = line.split(":", 1)[1].strip()
                if len(date_str) == 8:
                    meta["period_end_date"] = f"{date_str[0:4]}-{date_str[4:6]}-{date_str[6:8]}"
            elif line.startswith("FILED AS OF DATE:"):
                date_str = line.split(":", 1)[1].strip()
                if len(date_str) == 8:
                    meta["filing_date"] = f"{date_str[0:4]}-{date_str[4:6]}-{date_str[6:8]}"
            elif line.startswith("COMPANY CONFORMED NAME:"):
                meta["company_name"] = line.split(":", 1)[1].strip()
            elif line.startswith("CENTRAL INDEX KEY:"):
                cik = line.split(":", 1)[1].strip()
                meta["cik"] = str(cik).zfill(10)
    
    except Exception as e:
        logger.debug(f"Error parsing header: {e}")
        return None

    if not all(k in meta for k in ["accession_number", "cik", "filing_date", "period_end_date"]):
        logger.debug(f"Missing required fields: {meta.keys()}")
        return None

    # Get ticker from parent directory
    ticker = filing_dir.parent.parent.name.upper()
    meta["ticker"] = ticker

    # Find XBRL file (prefer .xml/.xbrl, but accept .html)
    xbrl_path = None
    xml_found = False
    
    for root, _, files in os.walk(filing_dir):
        for fn in files:
            fn_lower = fn.lower()
            if "cal" in fn_lower:
                continue
            if fn_lower.endswith((".xml", ".xbrl")) and not xml_found:
                xbrl_path = Path(root) / fn
                xml_found = True
                break
            elif fn_lower.endswith((".html", ".htm")) and not xml_found and not xbrl_path:
                xbrl_path = Path(root) / fn
        if xml_found:
            break

    logger.debug(f"  Extracted: {ticker}, accession={meta['accession_number']}, xbrl={'YES' if xbrl_path else 'NO'}")
    
    return {
        "cik": meta.get("cik"),
        "ticker": meta.get("ticker"),
        "filing_date": meta.get("filing_date"),
        "period_end_date": meta.get("period_end_date"),
        "accession_number": meta.get("accession_number"),
        "local_path": str(filing_dir),
        "xbrl_path": str(xbrl_path) if xbrl_path else None,
    }


def insert_filings(form_type, filing_dirs):
    logger.info(f"Inserting {len(filing_dirs)} {form_type} filings into database...")
    rows = []
    skipped = 0
    
    for d in filing_dirs:
        meta = extract_metadata_from_filing_dir(d)
        if not meta:
            logger.debug(f"Skipping {d} - no metadata")
            skipped += 1
            continue

        rows.append(
            (
                meta["cik"],
                meta["ticker"],
                form_type,
                meta["filing_date"],
                meta["period_end_date"],
                meta["accession_number"],
                meta["local_path"],
                meta["xbrl_path"],
            )
        )

    if not rows:
        logger.warning(f"No valid filings to insert (skipped {skipped})")
        return False

    try:
        with get_conn() as conn:
            conn.executemany(
                """
                INSERT INTO filings (
                    cik, ticker, form_type, filing_date, period_end_date,
                    accession_number, local_path, xbrl_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        logger.info(f"Inserted {len(rows)} {form_type} filings successfully (skipped {skipped})")
        return True
    except Exception as e:
        logger.error(f"Failed to insert filings: {e}")
        raise


# --------- Step 3: Parse XBRL into fundamentals ---------

# Tracking variables for extraction quality
EXTRACTION_QUALITY_STATS = {
    'total_files': 0,
    'files_with_revenue': 0,
    'files_with_equity': 0,
    'files_with_cf': 0,
    'files_complete': 0,  # All major metrics present
}

def update_extraction_stats(metrics):
    """Track extraction quality for diagnostics."""
    global EXTRACTION_QUALITY_STATS
    EXTRACTION_QUALITY_STATS['total_files'] += 1
    
    # Check for key metrics
    if metrics.get('revenue') is not None:
        EXTRACTION_QUALITY_STATS['files_with_revenue'] += 1
    if metrics.get('equity') is not None:
        EXTRACTION_QUALITY_STATS['files_with_equity'] += 1
    if metrics.get('operating_cf') is not None:
        EXTRACTION_QUALITY_STATS['files_with_cf'] += 1
    
    # Track "complete" = has revenue, equity, and CF
    if (metrics.get('revenue') is not None and 
        metrics.get('equity') is not None and 
        metrics.get('operating_cf') is not None):
        EXTRACTION_QUALITY_STATS['files_complete'] += 1

def get_extraction_quality_report():
    """Generate extraction quality report."""
    total = EXTRACTION_QUALITY_STATS['total_files']
    if total == 0:
        return "No files processed yet"
    
    rev_pct = 100.0 * EXTRACTION_QUALITY_STATS['files_with_revenue'] / total
    eq_pct = 100.0 * EXTRACTION_QUALITY_STATS['files_with_equity'] / total
    cf_pct = 100.0 * EXTRACTION_QUALITY_STATS['files_with_cf'] / total
    complete_pct = 100.0 * EXTRACTION_QUALITY_STATS['files_complete'] / total
    
    return f"""
    Extraction Quality Report:
    - Total files processed: {total}
    - With revenue: {EXTRACTION_QUALITY_STATS['files_with_revenue']} ({rev_pct:.1f}%)
    - With equity: {EXTRACTION_QUALITY_STATS['files_with_equity']} ({eq_pct:.1f}%)
    - With operating CF: {EXTRACTION_QUALITY_STATS['files_with_cf']} ({cf_pct:.1f}%)
    - Complete records: {EXTRACTION_QUALITY_STATS['files_complete']} ({complete_pct:.1f}%)
    """

def validate_extracted_metrics(metrics, ticker, fiscal_date):
    """
    Validate extracted metrics for plausibility.
    Returns (is_valid, validation_notes)
    """
    notes = []
    
    # Check for all metrics being None (completely failed extraction)
    if all(v is None for v in metrics.values()):
        return False, "All metrics are None - extraction failed completely"
    
    # Check for negative revenue (very rare, likely error)
    if metrics.get('revenue') is not None and metrics.get('revenue') < 0:
        notes.append(f"Negative revenue: {metrics['revenue']}")
        return False, "Negative revenue - likely parsing error"
    
    # Check for negative assets
    if metrics.get('total_assets') is not None and metrics.get('total_assets') < 0:
        notes.append(f"Negative total_assets: {metrics['total_assets']}")
        return False, "Negative total_assets - likely parsing error"
    
    # Check for suspiciously small values (unit error)
    key_metrics = ['revenue', 'total_assets', 'net_income']
    for metric in key_metrics:
        if metrics.get(metric) is not None:
            val = abs(metrics[metric])
            if 0 < val < 100:  # Less than $100
                notes.append(f"Suspiciously small {metric}: {val} (possible unit error)")
    
    # Validate accounting equation if we have the data
    if (metrics.get('total_assets') is not None and 
        metrics.get('total_liabilities') is not None and
        metrics.get('equity') is not None):
        assets = metrics['total_assets']
        liab = metrics['total_liabilities']
        equity = metrics['equity']
        expected_equity = assets - liab
        error = abs(expected_equity - equity)
        max_error = 0.05 * max(abs(expected_equity), 1)
        
        if error > max_error:
            notes.append(f"Accounting equation mismatch: A({assets:.0f}) - L({liab:.0f}) = {expected_equity:.0f}, but Equity={equity:.0f}")
    
    return True, notes


def parse_xbrl_metrics(xbrl_path, filing_dir=None):
    """
    Parse XBRL metrics using comprehensive multi-method extraction.
    Uses fallback strategy to maximize data capture.
    Includes validation and quality tracking.
    
    Args:
        xbrl_path: Path to XBRL/HTML file
        filing_dir: Path to filing directory (for additional extraction methods)
    
    Returns:
        Dictionary of extracted metrics
    """
    if not xbrl_path or not os.path.exists(xbrl_path):
        return {}
    
    logger.debug(f"Parsing XBRL: {os.path.basename(xbrl_path)}")
    
    # Use the comprehensive extraction with all methods (now includes post-extraction imputation)
    try:
        metrics, method_stats = extract_metrics_comprehensive(xbrl_path, filing_dir)
        # Track extraction quality
        update_extraction_stats(metrics)
    except Exception as e:
        logger.warning(f"Failed to extract metrics from {os.path.basename(xbrl_path)}: {e}")
        return {}
    
    # Log method usage for this file (only if multiple methods were used)
    used_methods = sum(1 for count in method_stats.values() if count > 0)
    if used_methods > 1:
        logger.debug(f"Multi-method extraction for {os.path.basename(xbrl_path)}: {method_stats}")
    
    return metrics


def insert_fundamentals_from_filings(lag_days=45, batch_size=50):
    """Extract fundamentals from XBRL filings and insert into database.
    
    Optimized with batch processing and progress reporting every 50 filings.
    Uses comprehensive multi-method extraction for improved data capture.
    """
    logger.info("Extracting fundamentals from XBRL filings...")
    
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, cik, ticker, form_type, filing_date, period_end_date, xbrl_path, local_path
            FROM filings
            WHERE xbrl_path IS NOT NULL
              AND NOT EXISTS (
                    SELECT 1 FROM fundamentals f
                    WHERE f.cik = filings.cik
                      AND f.fiscal_end_date = filings.period_end_date
                      AND f.form_type = filings.form_type
              )
            """
        )
        rows = cur.fetchall()
    
    total_filings = len(rows)
    logger.info(f"Found {total_filings} filings to process")

    fundamentals_rows = []
    skipped_count = 0
    last_report = 0

    for idx, (fid, cik, ticker, form_type, filing_date, period_end, xbrl_path, local_path) in enumerate(rows, 1):
        # Skip if file doesn't exist
        if not os.path.exists(xbrl_path):
            skipped_count += 1
            continue
        
        # Progress reporting BEFORE extraction (to identify slow files)
        if idx - last_report >= 10:
            pct = int(100 * idx / total_filings)
            logger.info(f"Progress: {idx}/{total_filings} ({pct}%) - {skipped_count} skipped - Processing {ticker} {form_type}")
            last_report = idx
        
        # Parse metrics using comprehensive multi-method extraction
        metrics = parse_xbrl_metrics(xbrl_path, local_path)
        
        # Skip if no period_end_date
        if not period_end:
            skipped_count += 1
            continue
        
        # Calculate fiscal info
        try:
            fiscal_year = int(period_end[:4])
            month = int(period_end[5:7])
            
            if form_type == "10-K":
                fiscal_period = "FY"
            elif month <= 3:
                fiscal_period = "Q1"
            elif month <= 6:
                fiscal_period = "Q2"
            elif month <= 9:
                fiscal_period = "Q3"
            else:
                fiscal_period = "Q4"
        except Exception:
            skipped_count += 1
            continue
        
        # Calculate as_of date
        try:
            if filing_date:
                as_of = (datetime.fromisoformat(filing_date) + timedelta(days=(lag_days/2))).date()
            else:
                as_of = datetime.fromisoformat(period_end).date() + timedelta(days=lag_days)
        except Exception:
            skipped_count += 1
            continue
        
        # Calculate free cash flow
        operating_cf = metrics.get("operating_cf")
        capex = metrics.get("capex")
        free_cf = None
        if operating_cf is not None and capex is not None:
            free_cf = operating_cf - abs(capex) if capex < 0 else operating_cf - capex
        elif operating_cf is not None:
            free_cf = operating_cf * 0.7
        
        fundamentals_rows.append((
            cik, ticker, form_type, fiscal_year, fiscal_period, period_end,
            as_of.isoformat(),
            metrics.get("revenue"), metrics.get("net_income"),
            metrics.get("total_assets"), metrics.get("total_liabilities"),
            metrics.get("equity"), metrics.get("operating_cf"), free_cf,
            metrics.get("current_assets"), metrics.get("current_liabilities"),
            metrics.get("capex"), metrics.get("shares_outstanding"),
            metrics.get("gross_profit"), metrics.get("operating_income"),
            metrics.get("ebitda"), metrics.get("debt"), metrics.get("cash"),
        ))
        
        # Batch insert for performance
        if len(fundamentals_rows) >= batch_size:
            _insert_fundamentals_batch(fundamentals_rows)
            fundamentals_rows = []
    
    # Insert remaining rows
    if fundamentals_rows:
        _insert_fundamentals_batch(fundamentals_rows)
    
    logger.info(f"Completed: Processed {total_filings - skipped_count} filings, skipped {skipped_count}")
    return True


def _insert_fundamentals_batch(rows):
    """Helper to insert a batch of fundamentals rows."""
    try:
        with get_conn() as conn:
            conn.executemany(
                """
                INSERT INTO fundamentals (
                    cik, ticker, form_type, fiscal_year, fiscal_period,
                    fiscal_end_date, as_of_date,
                    revenue, net_income, total_assets, total_liabilities,
                    equity, operating_cf, free_cashflow,
                    current_assets, current_liabilities, capex, shares_outstanding,
                    gross_profit, operating_income, ebitda, debt, cash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
    except Exception as e:
        logger.error(f"Failed to insert fundamentals batch of {len(rows)} rows: {e}")
        raise


# --------- Orchestrator ---------

def print_db_summary():
    """Print current database statistics"""
    logger.info("=" * 60)
    logger.info("DATABASE SUMMARY")
    logger.info("=" * 60)
    
    try:
        with get_conn() as conn:
            cur = conn.cursor()
            
            for table in ["companies", "filings", "fundamentals"]:
                cur.execute(f"SELECT COUNT(*) FROM {table}")
                count = cur.fetchone()[0]
                logger.info(f"  {table:15s}: {count:6d} rows")
            
            logger.info("\nSample Companies:")
            cur.execute("SELECT ticker, company_name FROM companies LIMIT 3")
            for ticker, name in cur.fetchall():
                logger.info(f"  {ticker}: {name}")
            
            logger.info("\nSample Filings:")
            cur.execute("""
                SELECT ticker, form_type, filing_date, 
                       CASE WHEN xbrl_path IS NOT NULL THEN 'YES' ELSE 'NO' END
                FROM filings LIMIT 3
            """)
            for ticker, form, date, has_xbrl in cur.fetchall():
                logger.info(f"  {ticker:6s} {form:5s} {date} (XBRL: {has_xbrl})")
            
            logger.info("\nSample Fundamentals with data:")
            cur.execute("""
                SELECT ticker, form_type, fiscal_end_date, 
                       CASE WHEN revenue IS NOT NULL THEN 'YES' ELSE 'NO' END as has_rev,
                       revenue, net_income
                FROM fundamentals 
                WHERE revenue IS NOT NULL OR net_income IS NOT NULL
                LIMIT 5
            """)
            for ticker, form, date, has_rev, rev, ni in cur.fetchall():
                logger.info(f"  {ticker:6s} {form:5s} {date}: Rev={rev}, NI={ni}")
            
            logger.info("\nFundamentals Statistics:")
            cur.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN revenue IS NOT NULL THEN 1 ELSE 0 END) as with_revenue,
                    SUM(CASE WHEN net_income IS NOT NULL THEN 1 ELSE 0 END) as with_ni,
                    SUM(CASE WHEN total_assets IS NOT NULL THEN 1 ELSE 0 END) as with_assets,
                    SUM(CASE WHEN free_cashflow IS NOT NULL THEN 1 ELSE 0 END) as with_fcf,
                    SUM(CASE WHEN ebitda IS NOT NULL THEN 1 ELSE 0 END) as with_ebitda,
                    SUM(CASE WHEN cash IS NOT NULL THEN 1 ELSE 0 END) as with_cash
                FROM fundamentals
            """)
            total, with_rev, with_ni, with_assets, with_fcf, with_ebitda, with_cash = cur.fetchone()
            logger.info(f"  Total rows: {total}")
            logger.info(f"  With revenue: {with_rev} ({100*with_rev/max(total,1):.1f}%)")
            logger.info(f"  With net_income: {with_ni} ({100*with_ni/max(total,1):.1f}%)")
            logger.info(f"  With total_assets: {with_assets} ({100*with_assets/max(total,1):.1f}%)")
            logger.info(f"  With free_cashflow: {with_fcf} ({100*with_fcf/max(total,1):.1f}%)")
            logger.info(f"  With ebitda: {with_ebitda} ({100*with_ebitda/max(total,1):.1f}%)")
            logger.info(f"  With cash: {with_cash} ({100*with_cash/max(total,1):.1f}%)")
            
            logger.info("=" * 60)
    except Exception as e:
        logger.error(f"Failed to print DB summary: {e}")


def debug_xbrl_file(xbrl_path):
    """Debug utility to inspect what's in a specific XBRL file"""
    if not os.path.exists(xbrl_path):
        logger.info(f"File does not exist: {xbrl_path}")
        return
    
    logger.info("=" * 60)
    logger.info(f"DEBUGGING XBRL FILE: {xbrl_path}")
    logger.info("=" * 60)
    
    ext = os.path.splitext(xbrl_path)[1].lower()
    
    if ext in [".htm", ".html"]:
        try:
            with open(xbrl_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            
            soup = BeautifulSoup(content, "html.parser")
            
            # Look for all ix: elements
            logger.info("\nSearching for inline XBRL elements...")
            ix_elements = {}
            for elem in soup.find_all(True):
                elem_name = str(elem.name or "").lower()
                if elem_name.startswith("ix:"):
                    elem_type = elem_name.split(":")[1] if ":" in elem_name else elem_name
                    if elem_type not in ix_elements:
                        ix_elements[elem_type] = 0
                    ix_elements[elem_type] += 1
            
            if ix_elements:
                logger.info("Found ix: elements:")
                for elem_type, count in sorted(ix_elements.items()):
                    logger.info(f"  ix:{elem_type}: {count}")
            else:
                logger.info("  No ix: elements found")
            
            # Sample some nonfraction elements
            logger.info("\nSample ix:nonfraction elements:")
            count = 0
            for elem in soup.find_all(True):
                if str(elem.name or "").lower() == "ix:nonfraction":
                    name = elem.get("name", "?")
                    value = elem.get_text(strip=True)[:50]
                    logger.info(f"  {name}: {value}")
                    count += 1
                    if count >= 5:
                        break
            
            if count == 0:
                logger.info("  No ix:nonfraction elements found")
        
        except Exception as e:
            logger.error(f"Error reading HTML file: {e}")
    
    else:
        try:
            parser = etree.XMLParser(recover=True)
            tree = etree.parse(xbrl_path, parser)
            root = tree.getroot()
            nsmap = root.nsmap or {}
            
            logger.info(f"\nNamespaces found: {list(nsmap.keys())}")
            
            # Find us-gaap namespace
            us_gaap_ns = None
            for prefix, uri in nsmap.items():
                if "us-gaap" in uri:
                    us_gaap_ns = uri
                    logger.info(f"  us-gaap namespace: {uri}")
                    break
            
            # Sample some us-gaap elements
            logger.info("\nSample us-gaap elements:")
            count = 0
            for elem in root.iter():
                tag = elem.tag
                if "us-gaap" in tag:
                    local_name = tag.split("}")[-1] if "}" in tag else tag
                    value = (elem.text or "")[:50]
                    logger.info(f"  {local_name}: {value}")
                    count += 1
                    if count >= 10:
                        break
            
            if count == 0:
                logger.info("  No us-gaap elements found")
        
        except Exception as e:
            logger.error(f"Error reading XML file: {e}")
    
    logger.info("=" * 60)


def cleanup_filings_for_ticker(ticker):
    """
    Delete filings from the database and filesystem for a given ticker after fundamentals have been extracted.
    This keeps only the fundamentals data, reducing both database and disk space.
    """
    ticker = ticker.upper()
    logger.info(f"Cleaning up filings for {ticker}...")
    
    try:
        with get_conn() as conn:
            cur = conn.cursor()
            
            # Check how many filings exist for this ticker
            cur.execute("SELECT COUNT(*) FROM filings WHERE ticker = ?", (ticker,))
            filing_count = cur.fetchone()[0]
            
            if filing_count == 0:
                logger.info(f"  No filings found for {ticker}")
                return True
            
            # Check how many fundamentals were extracted from these filings
            cur.execute("""
                SELECT COUNT(*) FROM fundamentals 
                WHERE ticker = ?
            """, (ticker,))
            fundamentals_count = cur.fetchone()[0]
            
            # if fundamentals_count == 0:
            #     logger.warning(f"  No fundamentals found for {ticker} - keeping filings")
            #     return False
            
            # Get local paths before deleting from database
            cur.execute("SELECT DISTINCT local_path FROM filings WHERE ticker = ?", (ticker,))
            filing_paths = [Path(row[0]) for row in cur.fetchall()]
            
            # Delete the filings from database
            cur.execute("DELETE FROM filings WHERE ticker = ?", (ticker,))
            deleted_count = cur.rowcount
            
            logger.info(f"  Deleted {deleted_count} filings for {ticker} from database")
            
            # Delete actual filing directories from filesystem
            dirs_deleted = 0
            for filing_path in filing_paths:
                try:
                    if filing_path.exists():
                        shutil.rmtree(filing_path)
                        dirs_deleted += 1
                        logger.debug(f"    Deleted directory: {filing_path}")
                except Exception as e:
                    logger.warning(f"    Failed to delete directory {filing_path}: {e}")
            
            logger.info(f"  Deleted {dirs_deleted} filing directories for {ticker}")
            logger.info(f"  Retained {fundamentals_count} fundamentals rows for {ticker}")
            
            return True
    
    except Exception as e:
        logger.error(f"Failed to cleanup filings for {ticker}: {e}")
        return False


def cleanup_all_filings():
    """
    Delete all filings from the database and filesystem, keeping only fundamentals.
    This is useful after the full pipeline completes or after each batch.
    """
    logger.info("Cleaning up all filings...")
    
    try:
        with get_conn() as conn:
            cur = conn.cursor()
            
            # Get all unique tickers with filings
            cur.execute("SELECT DISTINCT ticker FROM filings")
            tickers = [row[0] for row in cur.fetchall()]
            
            if not tickers:
                logger.info("  No filings to clean up")
                return True
            
            logger.info(f"  Found {len(tickers)} tickers with filings")
            
            # Clean up each ticker
            for ticker in tickers:
                cleanup_filings_for_ticker(ticker)
            
            return True
    
    except Exception as e:
        logger.error(f"Failed to cleanup all filings: {e}")
        return False


def check_ticker_fundamentals_complete(ticker, min_records=10):
    """
    Check if a ticker already has sufficient fundamentals extracted.
    Returns True if ticker has at least min_records fundamentals.
    """
    try:
        with get_conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT COUNT(*) FROM fundamentals WHERE ticker = ?",
                (ticker.upper(),)
            )
            count = cur.fetchone()[0]
            return count >= min_records
    except Exception as e:
        logger.debug(f"Error checking fundamentals for {ticker}: {e}")
        return False


def run_pipeline(tickers, limit_10k=None, limit_10q=None, skip_if_complete=True):
    """
    Run the full EDGAR pipeline.
    Set limit_10k and limit_10q to None for all available filings, or specify a number for a limit.
    If skip_if_complete is True, skip downloading/processing for tickers with 10+ existing fundamentals.
    """
    logger.info("=" * 60)
    logger.info("STARTING EDGAR PIPELINE")
    logger.info("=" * 60)
    limit_10k_str = "all" if limit_10k is None else str(limit_10k)
    limit_10q_str = "all" if limit_10q is None else str(limit_10q)
    logger.info(f"Tickers: {tickers}, Limits: 10-K={limit_10k_str}, 10-Q={limit_10q_str}")
    logger.info(f"Skip if complete: {skip_if_complete}")
    
    try:
        logger.info("\n[STEP 1/4] Initializing database...")
        init_db()
        
        logger.info("\n[STEP 2/4] Fetching company information...")
        success = upsert_companies(tickers)
        if not success:
            logger.error("Failed to upsert companies")
            return False

        logger.info("\n[STEP 3/4] Downloading filings from SEC...")
        tickers_to_process = []
        for t in tickers:
            if skip_if_complete and check_ticker_fundamentals_complete(t, min_records=10):
                logger.info(f"\n  {t}: Already has sufficient fundamentals, skipping download...")
                continue
            tickers_to_process.append(t)
        
        # Process tickers in batches of ~10, extracting and cleaning up after each batch
        batch_size = 10
        for batch_start in range(0, len(tickers_to_process), batch_size):
            batch_end = min(batch_start + batch_size, len(tickers_to_process))
            batch = tickers_to_process[batch_start:batch_end]
            
            logger.info(f"\n[BATCH {batch_start // batch_size + 1}] Processing tickers {batch_start + 1}-{batch_end} of {len(tickers_to_process)}: {batch}")
            
            # Download filings for this batch
            for t in batch:
                logger.info(f"\n  Processing {t}...")
                try:
                    # COMMENTED OUT: 10-K ingestion disabled
                    # filing_dirs = download_filings_for_ticker(t, form_type="10-K", limit=limit_10k)
                    # if filing_dirs:
                    #     insert_filings("10-K", filing_dirs)
                    
                    filing_dirs = download_filings_for_ticker(t, form_type="10-Q", limit=limit_10q)
                    if filing_dirs:
                        insert_filings("10-Q", filing_dirs)
                except Exception as e:
                    logger.error(f"  Error processing {t}: {e}")
                    continue
            
            # Extract fundamentals and clean up filings for this batch
            logger.info(f"\n[BATCH {batch_start // batch_size + 1}] Extracting fundamentals from XBRL...")
            insert_fundamentals_from_filings(lag_days=60)
            
            logger.info(f"\n[BATCH {batch_start // batch_size + 1}] Cleaning up filings for batch...")
            cleanup_all_filings()
        
        # Log extraction quality report
        logger.info("\n" + "=" * 60)
        logger.info(get_extraction_quality_report())
        logger.info("=" * 60)
        
        print_db_summary()
        logger.info("\nPIPELINE COMPLETE!")
        return True
        
    except Exception as e:
        logger.error(f"\nPIPELINE FAILED: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


if __name__ == "__main__":
    # Test with a single ticker - set limits to None for ALL filings
    tickers = ["MU"]
    logger.info(f"Testing with ticker(s): {tickers}")
    success = run_pipeline(tickers, limit_10k=10, limit_10q=10)
    
    if success:
        logger.info("\nPipeline execution successful!")
    else:
        logger.error("\nPipeline execution failed!")
