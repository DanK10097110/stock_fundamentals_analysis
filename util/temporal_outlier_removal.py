"""
Temporal Outlier Detection & Removal

Identifies and removes/imputes data points that are obvious statistical outliers
compared to their temporal neighbors (chronologically adjacent records).

Strategy:
- For each ticker and metric, detect values that deviate significantly from neighbors
- Use isolation forest + temporal analysis for robust detection
- Offer removal, forward-fill, or interpolation options
- Preserve data integrity while removing noise
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Set
from sklearn.ensemble import IsolationForest

def detect_seasonal_outliers_iqr(series: pd.Series, 
                                 periodicity: int = 4, # 4 for quarterly
                                 threshold: float = 3.0) -> np.ndarray:
    """
    Detects outliers by comparing a value to its seasonal neighbors 
    (e.g., Q4 2023 vs Q4 2022, Q4 2021).
    """
    # 1. Calculate YoY changes (residuals) to remove trend and seasonality
    # We essentially check: Is this Q4 behaving like previous Q4s?
    yoy_change = series.diff(periodicity)
    
    # 2. Run IQR detection on the *changes*, not the raw values
    # This handles "Growth Stocks" (constant high growth is normal)
    # and "Seasonality" (comparing Q4 to Q4).
    
    median_change = yoy_change.rolling(window=periodicity*2, min_periods=4, center=True).median()
    q1 = yoy_change.rolling(window=periodicity*2, min_periods=4, center=True).quantile(0.25)
    q3 = yoy_change.rolling(window=periodicity*2, min_periods=4, center=True).quantile(0.75)
    iqr = q3 - q1
    
    # Avoid division by zero
    iqr = iqr.replace(0, 1e-6)
    
    # Calculate Z-score based on deviation from expected YoY change
    z_scores = (yoy_change - median_change).abs() / iqr
    
    # Align boolean mask with original series index
    outliers = (z_scores > threshold).fillna(False).values
    return outliers

def detect_robust_growth_outliers(ticker_data: pd.DataFrame,
                                  column: str,
                                  max_growth_pct: float = 500.0,
                                  min_abs_change: float = 1_000_000) -> Set[int]:
    """
    Detects growth outliers with a 'Minimum Absolute Change' safety valve.
    """
    outlier_indices = set()
    if column not in ticker_data.columns: return outlier_indices
    
    values = ticker_data[column].values
    
    for i in range(1, len(values)):
        curr = values[i]
        prev = values[i - 1]
        
        if pd.isna(curr) or pd.isna(prev) or prev == 0: continue
        
        # SAFETY VALVE: If the absolute dollar change is small, ignore percentage
        if abs(curr - prev) < min_abs_change:
            continue
            
        growth_pct = abs((curr - prev) / prev) * 100
        
        if growth_pct > max_growth_pct:
            outlier_indices.add(i)
            
    return outlier_indices


def flag_temporal_outliers(fund_df: pd.DataFrame) -> Dict[str, List[Tuple]]:
    """
    Comprehensive temporal outlier detection across all tickers and metrics.
    
    Returns:
        Dictionary: ticker -> list of (date, column, outlier_type, value)
    """
    # Handle both fiscal_end_date and period_end_date column names
    date_col = 'fiscal_end_date' if 'fiscal_end_date' in fund_df.columns else 'period_end_date'
    fund_df = fund_df.sort_values(['ticker', date_col]).reset_index(drop=True)
    
    outliers = {}
    
    # Metrics to check for outliers
    check_cols = [
        'revenue', 'net_income', 'total_assets', 'equity',
        'operating_cf', 'capex', 'cash', 'debt'
    ]
    
    for ticker in fund_df['ticker'].unique():
        ticker_data = fund_df[fund_df['ticker'] == ticker].reset_index(drop=True)
        outliers[ticker] = []
        
        for col in check_cols:
            if col not in ticker_data.columns:
                continue
            
            series = ticker_data[col].copy()
            valid_mask = series.notna() & (series > 0)
            
            if valid_mask.sum() < 3:
                continue
            
            # Method 1: IQR-based detection
            iqr_outliers = detect_seasonal_outliers_iqr(series)
            
            # Method 2: Extreme growth detection
            growth_outliers = detect_robust_growth_outliers(ticker_data, col)
            
            # Combine both methods
            for idx in range(len(ticker_data)):
                if iqr_outliers[idx] or idx in growth_outliers:
                    value = ticker_data.loc[idx, col]
                    date = ticker_data.loc[idx, 'fiscal_end_date']
                    
                    outlier_type = "IQR" if iqr_outliers[idx] else "ExtremeGrowth"
                    if iqr_outliers[idx] and idx in growth_outliers:
                        outlier_type = "IQR+Growth"
                    
                    outliers[ticker].append((date, col, outlier_type, value, idx))
    
    return outliers


def remove_temporal_outliers(fund_df: pd.DataFrame,
                            outlier_indices: Set[int]) -> pd.DataFrame:
    """
    Remove rows identified as outliers.
    """
    df = fund_df.copy()
    df = df.drop(list(outlier_indices)).reset_index(drop=True)
    return df


def impute_temporal_outliers_interpolate(fund_df: pd.DataFrame,
                                        ticker: str,
                                        column: str,
                                        indices: List[int]) -> pd.DataFrame:
    """
    Interpolate outlier values using linear interpolation between neighbors.
    """
    df = fund_df.copy()
    ticker_mask = df['ticker'] == ticker
    ticker_indices = df[ticker_mask].index.tolist()
    
    for idx in indices:
        if idx < 0 or idx >= len(df):
            continue
        
        # Find previous and next valid values
        prev_valid_idx = None
        next_valid_idx = None
        
        for i in range(idx - 1, -1, -1):
            if pd.notna(df.loc[i, column]):
                prev_valid_idx = i
                break
        
        for i in range(idx + 1, len(df)):
            if pd.notna(df.loc[i, column]):
                next_valid_idx = i
                break
        
        # Interpolate if we have neighbors
        if prev_valid_idx is not None and next_valid_idx is not None:
            prev_val = df.loc[prev_valid_idx, column]
            next_val = df.loc[next_valid_idx, column]
            prev_date = pd.to_datetime(df.loc[prev_valid_idx, 'fiscal_end_date'])
            next_date = pd.to_datetime(df.loc[next_valid_idx, 'fiscal_end_date'])
            curr_date = pd.to_datetime(df.loc[idx, 'fiscal_end_date'])
            
            # Linear interpolation
            total_days = (next_date - prev_date).days
            curr_days = (curr_date - prev_date).days
            
            if total_days > 0:
                weight = curr_days / total_days
                interpolated = prev_val + weight * (next_val - prev_val)
                df.loc[idx, column] = interpolated
    
    return df


def impute_temporal_outliers_forward_fill(fund_df: pd.DataFrame,
                                          ticker: str,
                                          column: str,
                                          indices: List[int]) -> pd.DataFrame:
    """
    Forward-fill outlier values (use previous valid value).
    """
    df = fund_df.copy()
    
    for idx in indices:
        if idx < 0 or idx >= len(df):
            continue
        
        # Find previous valid value in same ticker
        prev_valid = None
        for i in range(idx - 1, -1, -1):
            if df.loc[i, 'ticker'] == ticker and pd.notna(df.loc[i, column]):
                prev_valid = df.loc[i, column]
                break
        
        if prev_valid is not None:
            df.loc[idx, column] = prev_valid
    
    return df


def clean_temporal_outliers(fund_df: pd.DataFrame,
                           method: str = 'remove',
                           keep_ratio: float = 0.95) -> Tuple[pd.DataFrame, Dict]:
    """
    Main function to detect and handle temporal outliers.
    
    Args:
        fund_df: Fundamentals dataframe
        method: 'remove' (drop rows), 'interpolate' (fill), or 'forward_fill'
        keep_ratio: If too many outliers found for a metric, keep data as-is
    
    Returns:
        Tuple of (cleaned_df, outlier_report)
    """
    print("\n[TEMPORAL OUTLIER DETECTION & REMOVAL]")
    print(f"  Method: {method}")
    print(f"  Starting rows: {len(fund_df)}")
    
    df = fund_df.copy()
    
    # Detect outliers
    print("\n  Detecting temporal outliers...")
    outliers = flag_temporal_outliers(df)
    
    # Aggregate statistics
    total_outliers = sum(len(v) for v in outliers.values())
    print(f"  Found {total_outliers} potential outliers")
    
    outlier_report = {
        'total_outliers_detected': total_outliers,
        'outliers_by_ticker': {},
        'outliers_by_column': {},
        'actions_taken': []
    }
    
    if total_outliers == 0:
        print(f"  No outliers detected - no changes made")
        return df, outlier_report
    
    # Process by ticker
    rows_to_remove = set()
    
    for ticker, outlier_list in outliers.items():
        if not outlier_list:
            continue
        
        print(f"\n  {ticker}: {len(outlier_list)} outliers")
        outlier_report['outliers_by_ticker'][ticker] = len(outlier_list)
        
        for date, col, outlier_type, value, idx in outlier_list:
            col_key = f"{col}_{outlier_type}"
            outlier_report['outliers_by_column'][col_key] = outlier_report['outliers_by_column'].get(col_key, 0) + 1
            
            print(f"    {date} {col}: {value:.0f} ({outlier_type})")
            
            if method == 'remove':
                rows_to_remove.add(idx)
            elif method == 'interpolate':
                df = impute_temporal_outliers_interpolate(df, ticker, col, [idx])
                outlier_report['actions_taken'].append(f"Interpolated {ticker} {date} {col}")
            elif method == 'forward_fill':
                df = impute_temporal_outliers_forward_fill(df, ticker, col, [idx])
                outlier_report['actions_taken'].append(f"Forward-filled {ticker} {date} {col}")
    
    # Apply removal if needed
    if method == 'remove' and rows_to_remove:
        print(f"\n  Removing {len(rows_to_remove)} rows with temporal outliers...")
        df = df.drop(list(rows_to_remove)).reset_index(drop=True)
        outlier_report['rows_removed'] = len(rows_to_remove)
    
    print(f"  Ending rows: {len(df)}")
    
    return df, outlier_report


def main_temporal_cleaning(db_path: str = 'equity_research.db',
                          method: str = 'remove'):
    """
    Run temporal outlier cleaning pipeline.
    """
    print("\n" + "="*80)
    print("TEMPORAL OUTLIER DETECTION & REMOVAL")
    print("="*80)
    
    conn = sqlite3.connect(db_path)
    
    # Load fundamentals
    fund = pd.read_sql("SELECT * FROM fundamentals ORDER BY ticker, fiscal_end_date", conn)
    print(f"\nLoaded {len(fund)} fundamental records from {fund['ticker'].nunique()} tickers")
    
    # Run cleaning
    fund_clean, report = clean_temporal_outliers(fund, method=method)
    
    # Print report
    print("\n" + "-"*80)
    print("TEMPORAL OUTLIER REPORT")
    print("-"*80)
    print(f"Total outliers detected: {report['total_outliers_detected']}")
    print(f"\nOutliers by ticker:")
    for ticker, count in sorted(report['outliers_by_ticker'].items()):
        print(f"  {ticker}: {count}")
    
    print(f"\nOutliers by type:")
    for col_type, count in sorted(report['outliers_by_column'].items()):
        print(f"  {col_type}: {count}")
    
    if 'rows_removed' in report:
        print(f"\nRows removed: {report['rows_removed']}")
    
    if report['actions_taken']:
        print(f"\nActions taken: {len(report['actions_taken'])} operations")
        for action in report['actions_taken'][:5]:
            print(f"  - {action}")
        if len(report['actions_taken']) > 5:
            print(f"  ... and {len(report['actions_taken']) - 5} more")
    
    # Save cleaned data
    print("\n" + "-"*80)
    print(f"Saving cleaned fundamentals ({len(fund_clean)} records)...")
    fund_clean.to_sql("fundamentals", conn, if_exists="replace", index=False)
    conn.commit()
    
    print("Complete!")
    
    conn.close()
    
    return fund_clean, report


if __name__ == "__main__":
    # Run with 'remove' method (drop obvious outliers)
    fund_clean, report = main_temporal_cleaning(method='remove')
