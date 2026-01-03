"""
Data Quality & Integrity Validation Module

Provides comprehensive data cleaning, validation, and gap-filling methods
for fundamentals and engineered features.

Key functions:
- validate_fundamentals_integrity(): Check for consistency and logical errors
- clean_fundamentals(): Fix data quality issues
- identify_data_gaps(): Find missing data and temporal inconsistencies
- impute_missing_fundamentals(): Fill gaps intelligently
- validate_features(): Check feature computation correctness
- recompute_features_safe(): Recompute with validation
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class DataQualityReport:
    """Container for data quality validation results."""
    total_rows: int
    rows_with_errors: int
    error_types: Dict[str, int]
    missing_data: Dict[str, float]  # Column -> % missing
    consistency_issues: List[str]
    recommendations: List[str]
    
    def __repr__(self):
        return f"""
DataQualityReport:
  Total rows: {self.total_rows}
  Rows with errors: {self.rows_with_errors}
  Error types: {self.error_types}
  Missing data (>10%): {[(k, v) for k, v in self.missing_data.items() if v > 10]}
  Consistency issues: {len(self.consistency_issues)}
  Recommendations: {self.recommendations}
"""


# ==================== FUNDAMENTALS VALIDATION =====================

def validate_accounting_equation(fund_df: pd.DataFrame, 
                                 tolerance_pct: float = 0.05) -> Tuple[pd.DataFrame, List[str]]:
    """
    Validate Assets = Liabilities + Equity.
    Returns rows with mismatches and list of issues found.
    
    Args:
        fund_df: Fundamentals dataframe
        tolerance_pct: Allowed relative error (5% = 0.05)
    
    Returns:
        Tuple of (error_rows, error_messages)
    """
    errors = []
    error_indices = []
    
    # Reset index to avoid issues with non-sequential indices
    df_indexed = fund_df.reset_index(drop=True)
    
    for idx, row in df_indexed.iterrows():
        assets = row['total_assets']
        liabilities = row['total_liabilities']
        equity = row['equity']
        
        # Skip if any required field is missing
        if pd.isna(assets) or pd.isna(liabilities) or pd.isna(equity):
            continue
        
        # Check if values are suspiciously small (likely unit error)
        if assets < 100 or liabilities < 100 or equity < 100:
            # Small values might indicate unit conversion issue (millions vs thousands)
            if abs(assets) > 1:  # Only warn if there's meaningful data
                errors.append(f"{row['ticker']} {row['fiscal_end_date']}: Suspiciously small values (unit issue?)")
                error_indices.append(idx)
            continue
        
        # Calculate expected equity
        expected_equity = assets - liabilities
        
        # Relative error tolerance
        max_allowed_error = tolerance_pct * max(abs(expected_equity), 1)
        actual_error = abs(expected_equity - equity)
        
        if actual_error > max_allowed_error:
            errors.append(
                f"{row['ticker']} {row['fiscal_end_date']}: "
                f"Assets({assets:.0f}) - Liabilities({liabilities:.0f}) = {expected_equity:.0f}, "
                f"but Equity = {equity:.0f} (error: {actual_error:.0f})"
            )
            error_indices.append(idx)
    
    error_df = df_indexed.iloc[error_indices].copy() if error_indices else pd.DataFrame()
    return error_df, errors


def validate_logical_constraints(fund_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Check financial statement logical constraints:
    - Revenue > 0
    - Gross profit <= Revenue
    - Operating income <= Gross profit (or net income)
    - Current assets, liabilities, assets all >= 0
    """
    errors = []
    error_indices = set()
    
    # Reset index to avoid issues
    df_indexed = fund_df.reset_index(drop=True)
    
    # Negative revenue
    neg_rev = df_indexed[df_indexed['revenue'] < 0]
    if not neg_rev.empty:
        for idx, row in neg_rev.iterrows():
            errors.append(f"{row['ticker']} {row['fiscal_end_date']}: Negative revenue ({row['revenue']:.0f})")
            error_indices.add(idx)
    
    # Negative assets/liabilities/equity
    for col in ['total_assets', 'total_liabilities', 'equity', 'current_assets', 'current_liabilities']:
        if col in df_indexed.columns:
            neg = df_indexed[df_indexed[col] < 0]
            if not neg.empty:
                for idx, row in neg.iterrows():
                    errors.append(f"{row['ticker']} {row['fiscal_end_date']}: Negative {col} ({row[col]:.0f})")
                    error_indices.add(idx)
    
    # Gross profit > revenue
    gp_check = df_indexed[(df_indexed['gross_profit'] > df_indexed['revenue']) & 
                       df_indexed['revenue'].notna() & df_indexed['gross_profit'].notna()]
    if not gp_check.empty:
        for idx, row in gp_check.iterrows():
            errors.append(f"{row['ticker']} {row['fiscal_end_date']}: Gross profit ({row['gross_profit']:.0f}) > Revenue ({row['revenue']:.0f})")
            error_indices.add(idx)
    
    # Operating income > Gross profit
    oi_check = df_indexed[(df_indexed['operating_income'] > df_indexed['gross_profit']) & 
                       df_indexed['gross_profit'].notna() & df_indexed['operating_income'].notna()]
    if not oi_check.empty:
        for idx, row in oi_check.iterrows():
            errors.append(f"{row['ticker']} {row['fiscal_end_date']}: Operating income ({row['operating_income']:.0f}) > Gross profit ({row['gross_profit']:.0f})")
            error_indices.add(idx)
    
    error_df = df_indexed.iloc[list(error_indices)].copy() if error_indices else pd.DataFrame()
    return error_df, errors


def validate_temporal_consistency(fund_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Check temporal consistency for each ticker:
    - No duplicate fiscal_end_dates
    - Proper ordering by date
    - Growth rates are reasonable (not infinite jumps)
    """
    errors = []
    
    for ticker in fund_df['ticker'].unique():
        ticker_data = fund_df[fund_df['ticker'] == ticker].sort_values('fiscal_end_date')
        
        # Check for duplicates
        duplicates = ticker_data[ticker_data.duplicated(subset=['fiscal_end_date'], keep=False)]
        if not duplicates.empty:
            for date in duplicates['fiscal_end_date'].unique():
                errors.append(f"{ticker}: Duplicate fiscal_end_date {date}")
        
        # Check for revenue consistency (growth shouldn't be >1000% or <-100%)
        if len(ticker_data) > 1 and 'revenue' in ticker_data.columns:
            rev = ticker_data[['fiscal_end_date', 'revenue']].copy().reset_index(drop=True)
            rev = rev[rev['revenue'].notna() & (rev['revenue'] > 0)].reset_index(drop=True)
            if len(rev) > 1:
                growth = rev['revenue'].pct_change()
                extreme_growth = growth[(growth > 10) | (growth < -1)]  # > 1000% or < -100%
                for growth_idx in extreme_growth.index:
                    if growth_idx < len(rev):
                        date = rev.loc[growth_idx, 'fiscal_end_date']
                        g = extreme_growth[growth_idx]
                        errors.append(f"{ticker}: Extreme revenue growth {g:.1%} at {date}")
    
    # Return indices of problematic rows
    problem_indices = set()
    for error in errors:
        # This is approximate - we'd need to parse the error message
        pass
    
    return pd.DataFrame(), errors


def validate_fundamentals_integrity(fund_df: pd.DataFrame) -> DataQualityReport:
    """
    Comprehensive validation of fundamentals data.
    """
    total_rows = len(fund_df)
    
    # Run all validation checks
    acc_errors_df, acc_errors = validate_accounting_equation(fund_df)
    logic_errors_df, logic_errors = validate_logical_constraints(fund_df)
    temp_errors_df, temp_errors = validate_temporal_consistency(fund_df)
    
    all_error_indices = set(acc_errors_df.index) | set(logic_errors_df.index) | set(temp_errors_df.index)
    rows_with_errors = len(all_error_indices)
    
    # Categorize errors
    error_types = {
        'accounting_equation': len(acc_errors),
        'logical_constraints': len(logic_errors),
        'temporal_consistency': len(temp_errors),
    }
    
    # Missing data analysis
    missing_data = {}
    for col in fund_df.columns:
        missing_pct = (fund_df[col].isna().sum() / total_rows) * 100
        if missing_pct > 0:
            missing_data[col] = missing_pct
    
    # Recommendations
    recommendations = []
    if rows_with_errors > 0:
        recommendations.append(f"Review and fix {rows_with_errors} rows with validation errors")
    if len(missing_data) > 5:
        recommendations.append(f"High missing data: {sum(1 for v in missing_data.values() if v > 50)} columns >50% missing")
    
    consistency_issues = acc_errors + logic_errors + temp_errors
    
    return DataQualityReport(
        total_rows=total_rows,
        rows_with_errors=rows_with_errors,
        error_types=error_types,
        missing_data=missing_data,
        consistency_issues=consistency_issues[:10],  # First 10 for brevity
        recommendations=recommendations
    )


# ==================== FUNDAMENTALS CLEANING =====================

def fix_unit_errors(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect and fix common unit conversion errors (millions vs thousands, etc).
    
    Strategy:
    1. For each ticker, identify "normal" scale for key metrics
    2. Flag records that are orders of magnitude off
    3. Apply conversion if needed
    """
    df = fund_df.copy()
    
    for ticker in df['ticker'].unique():
        ticker_mask = df['ticker'] == ticker
        ticker_data = df[ticker_mask]
        
        # For revenue: find median non-zero value
        revenues = ticker_data[ticker_data['revenue'] > 0]['revenue']
        if len(revenues) > 2:
            median_rev = revenues.median()
            
            # Check for outliers that are exactly 1000x or 0.001x off
            for idx in ticker_data.index:
                rev = df.loc[idx, 'revenue']
                if pd.notna(rev) and rev > 0:
                    ratio = rev / median_rev
                    if ratio > 100:  # Likely needs division
                        # Check if dividing by 1000 brings it closer
                        if abs(rev / 1000 - median_rev) < abs(rev - median_rev) / 10:
                            df.loc[idx, 'revenue'] = rev / 1000
                            # Also scale related items
                            for col in ['net_income', 'gross_profit', 'operating_income', 'free_cashflow']:
                                if pd.notna(df.loc[idx, col]):
                                    df.loc[idx, col] = df.loc[idx, col] / 1000
    
    return df


def impute_missing_equity(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing equity values using accounting equation: Equity = Assets - Liabilities
    """
    df = fund_df.copy()
    
    # Where equity is missing but assets and liabilities exist
    mask = df['equity'].isna() & df['total_assets'].notna() & df['total_liabilities'].notna()
    df.loc[mask, 'equity'] = df.loc[mask, 'total_assets'] - df.loc[mask, 'total_liabilities']
    
    return df


def impute_missing_liabilities(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing liabilities using: Liabilities = Assets - Equity
    """
    df = fund_df.copy()
    
    mask = df['total_liabilities'].isna() & df['total_assets'].notna() & df['equity'].notna()
    df.loc[mask, 'total_liabilities'] = df.loc[mask, 'total_assets'] - df.loc[mask, 'equity']
    
    return df


def impute_missing_assets(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing assets using: Assets = Liabilities + Equity
    """
    df = fund_df.copy()
    
    mask = df['total_assets'].isna() & df['total_liabilities'].notna() & df['equity'].notna()
    df.loc[mask, 'total_assets'] = df.loc[mask, 'total_liabilities'] + df.loc[mask, 'equity']
    
    return df


def forward_fill_by_ticker(fund_df: pd.DataFrame, 
                           columns: List[str],
                           max_periods: int = 4) -> pd.DataFrame:
    """
    Forward-fill missing values within each ticker.
    Useful for quarterly reports where one metric might be missing temporarily.
    
    Args:
        fund_df: Fundamentals dataframe
        columns: Columns to forward-fill
        max_periods: Maximum quarters to forward-fill (4 = 1 year)
    """
    df = fund_df.copy()
    df = df.sort_values(['ticker', 'fiscal_end_date'])
    
    for col in columns:
        if col in df.columns:
            df[col] = df.groupby('ticker')[col].transform(lambda x: x.ffill(limit=max_periods))
    
    return df


def winsorize_fundamentals(fund_df: pd.DataFrame,
                          columns: Optional[List[str]] = None,
                          lower_pctl: float = 1.0,
                          upper_pctl: float = 99.0) -> pd.DataFrame:
    """
    Winsorize outliers in fundamental metrics by ticker.
    """
    df = fund_df.copy()
    
    if columns is None:
        # Auto-select numerical columns
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    for ticker in df['ticker'].unique():
        ticker_mask = df['ticker'] == ticker
        
        for col in columns:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                ticker_col = df.loc[ticker_mask, col]
                valid = ticker_col.dropna()
                
                if len(valid) > 0:
                    lower = valid.quantile(lower_pctl / 100)
                    upper = valid.quantile(upper_pctl / 100)
                    
                    df.loc[ticker_mask, col] = df.loc[ticker_mask, col].clip(lower=lower, upper=upper)
    
    return df


def clean_fundamentals(fund_df: pd.DataFrame, 
                       db_path: str = 'equity_research.db',
                       apply_fixes: bool = True) -> pd.DataFrame:
    """
    Comprehensive cleaning pipeline for fundamentals.
    
    Steps:
    1. Fix unit errors
    2. Impute missing values using accounting equations
    3. Forward-fill sparse columns
    4. Remove remaining rows with critical missing data
    5. Winsorize outliers
    """
    df = fund_df.copy()
    
    print("\n[CLEANING] Fundamentals Data Cleaning Pipeline")
    print(f"  Starting rows: {len(df)}")
    
    if apply_fixes:
        # Step 1: Fix unit errors
        print("  [1] Fixing unit errors...")
        df = fix_unit_errors(df)
        
        # Step 2: Impute missing values using accounting equations
        print("  [2] Imputing missing balance sheet items...")
        before_impute = df['equity'].isna().sum()
        df = impute_missing_equity(df)
        df = impute_missing_liabilities(df)
        df = impute_missing_assets(df)
        after_impute = df['equity'].isna().sum()
        print(f"      Equity: {before_impute} -> {after_impute} missing")
        
        # Step 3: Forward-fill sparse columns
        print("  [3] Forward-filling sparse columns...")
        sparse_cols = ['capex', 'operating_cf', 'free_cashflow', 'shares_outstanding']
        for col in sparse_cols:
            if col in df.columns:
                before = df[col].isna().sum()
                df = forward_fill_by_ticker(df, [col], max_periods=2)
                after = df[col].isna().sum()
                print(f"      {col}: {before} -> {after} missing")
        
        # Step 4: Remove rows with critical missing data
        print("  [4] Removing rows with critical missing data...")
        critical_cols = ['ticker', 'fiscal_end_date', 'total_assets', 'net_income', 'revenue']
        before_drop = len(df)
        df = df.dropna(subset=critical_cols)
        after_drop = len(df)
        print(f"      Removed {before_drop - after_drop} rows with missing critical data")
        
        # Step 5: Winsorize outliers
        print("  [5] Winsorizing outliers...")
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df = winsorize_fundamentals(df, columns=numerical_cols, lower_pctl=0.5, upper_pctl=99.5)
    
    print(f"  Ending rows: {len(df)}")
    
    return df


# ==================== DATA GAP ANALYSIS =====================

def identify_data_gaps(fund_df: pd.DataFrame) -> Dict[str, List[Tuple]]:
    """
    Identify gaps in fundamental data:
    - Missing quarters for each ticker
    - Time periods with sparse data
    - Sectors/industries with insufficient coverage
    """
    gaps = {}
    
    for ticker in fund_df['ticker'].unique():
        ticker_data = fund_df[fund_df['ticker'] == ticker].sort_values('fiscal_end_date')
        
        if len(ticker_data) < 2:
            gaps[ticker] = [("insufficient_data", f"Only {len(ticker_data)} records")]
            continue
        
        # Check for missing quarters
        dates = pd.to_datetime(ticker_data['fiscal_end_date'])
        date_diffs = dates.diff()
        
        # Normal gap is ~90 days (quarter) or ~365 days (year)
        large_gaps = []
        for idx, diff in date_diffs.items():
            if pd.notna(diff):
                days = diff.days
                # Flag gaps > 200 days (unusual inter-report gap) or < 60 days (duplicate/error)
                if days > 200 or days < 60:
                    date = ticker_data.loc[idx, 'fiscal_end_date']
                    large_gaps.append(('large_date_gap', f"{days} days at {date}"))
        
        # Count missing columns by period
        missing_cols = ticker_data.isna().sum()
        high_missing = [(col, ticker_data[col].isna().sum()) 
                       for col in missing_cols[missing_cols > len(ticker_data) * 0.5].index]
        
        if large_gaps or high_missing:
            gaps[ticker] = large_gaps + [('high_missing_cols', high_missing)]
    
    return gaps


# ==================== FEATURES VALIDATION =====================

def validate_features_computation(feat_df: pd.DataFrame, 
                                  fund_df: pd.DataFrame) -> DataQualityReport:
    """
    Validate that engineered features are computed correctly.
    """
    total_rows = len(feat_df)
    errors = []
    
    # Check feature bounds
    for col in feat_df.columns:
        if col.startswith('z_'):  # Standardized features should be ~N(0,1)
            valid = feat_df[col].dropna()
            if len(valid) > 0:
                mean = valid.mean()
                std = valid.std()
                # Should be close to 0 and 1 respectively
                if abs(mean) > 0.1 or abs(std - 1.0) > 0.1:
                    errors.append(f"{col}: Mean={mean:.3f}, Std={std:.3f} (expected ~0, 1)")
    
    # Check for feature consistency with source fundamentals
    # Profit margin should be (net_income / revenue)
    if 'profit_margin' in feat_df.columns:
        merged = feat_df.merge(fund_df[['ticker', 'fiscal_end_date', 'revenue', 'net_income']], 
                               on='ticker', how='left', suffixes=('_feat', '_fund'))
        
        valid_mask = merged['profit_margin'].notna() & merged['revenue'].notna() & merged['net_income'].notna()
        if valid_mask.any():
            expected_margin = (merged.loc[valid_mask, 'net_income'] / merged.loc[valid_mask, 'revenue']).fillna(0)
            actual_margin = merged.loc[valid_mask, 'profit_margin']
            
            # Allow 1% difference due to rounding
            mismatches = (abs(expected_margin - actual_margin) > 0.01).sum()
            if mismatches > 0:
                errors.append(f"Profit margin: {mismatches} mismatches with source fundamentals")
    
    missing_data = {}
    for col in feat_df.columns:
        missing_pct = (feat_df[col].isna().sum() / total_rows) * 100
        if missing_pct > 0:
            missing_data[col] = missing_pct
    
    return DataQualityReport(
        total_rows=total_rows,
        rows_with_errors=len(errors),
        error_types={'computation_errors': len(errors)},
        missing_data=missing_data,
        consistency_issues=errors,
        recommendations=['Recompute features from cleaned fundamentals' if errors else []]
    )


# ==================== SAVE & REPORT =====================

def save_data_quality_report(report: DataQualityReport, 
                            output_path: str = 'data_quality_report.txt'):
    """Save validation report to file."""
    with open(output_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("DATA QUALITY REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Total rows analyzed: {report.total_rows}\n")
        f.write(f"Rows with errors: {report.rows_with_errors}\n")
        f.write(f"Error rate: {(report.rows_with_errors / report.total_rows * 100):.2f}%\n\n")
        
        f.write("ERROR TYPES:\n")
        for error_type, count in report.error_types.items():
            f.write(f"  {error_type}: {count}\n")
        
        f.write("\nMISSING DATA (>10%):\n")
        for col, pct in sorted(report.missing_data.items(), key=lambda x: -x[1]):
            if pct > 10:
                f.write(f"  {col}: {pct:.1f}%\n")
        
        f.write("\nCONSISTENCY ISSUES (first 20):\n")
        for issue in report.consistency_issues[:20]:
            f.write(f"  - {issue}\n")
        
        f.write("\nRECOMMENDATIONS:\n")
        for rec in report.recommendations:
            f.write(f"  - {rec}\n")
    
    print(f"Report saved to {output_path}")


# ==================== POST-EXTRACTION IMPUTATION =====================

def impute_missing_equity(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing equity values using accounting equation: equity = assets - liabilities.
    This addresses ~46% of missing equity records that have both assets and liabilities.
    
    Returns DataFrame with imputed equity values.
    """
    df = fund_df.copy()
    
    # Find rows where equity is missing but we can compute it
    missing_equity_mask = (df['equity'].isna() & 
                          df['total_assets'].notna() & 
                          df['total_liabilities'].notna())
    
    if missing_equity_mask.sum() > 0:
        df.loc[missing_equity_mask, 'equity'] = (
            df.loc[missing_equity_mask, 'total_assets'] - 
            df.loc[missing_equity_mask, 'total_liabilities']
        )
        print(f"Imputed equity for {missing_equity_mask.sum()} records using A - L")
    
    return df


def impute_missing_free_cashflow(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing free cashflow using: FCF = Operating CF - CapEx.
    This addresses missing FCF when both components are available.
    
    Returns DataFrame with imputed FCF values.
    """
    df = fund_df.copy()
    
    # Find rows where FCF is missing but we can compute it
    missing_fcf_mask = (df['free_cashflow'].isna() & 
                       df['operating_cf'].notna() & 
                       df['capex'].notna())
    
    if missing_fcf_mask.sum() > 0:
        # CapEx can be positive or negative; use absolute value
        capex_abs = df.loc[missing_fcf_mask, 'capex'].abs()
        df.loc[missing_fcf_mask, 'free_cashflow'] = (
            df.loc[missing_fcf_mask, 'operating_cf'] - capex_abs
        )
        print(f"Imputed free_cashflow for {missing_fcf_mask.sum()} records using OCF - CapEx")
    
    return df


def impute_operating_cf_from_fundamentals(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate missing operating cash flow from net income and other fundamentals.
    Uses conservative ratio: OCF ≈ Net Income * 0.75 (typical historical ratio).
    Only applies when we have net income but missing operating CF.
    
    Returns DataFrame with estimated OCF values.
    """
    df = fund_df.copy()
    
    # Find rows where OCF is missing but net income is available
    missing_ocf_mask = (df['operating_cf'].isna() & 
                       df['net_income'].notna() &
                       df['total_assets'].notna())  # Have assets suggests complete data
    
    if missing_ocf_mask.sum() > 0:
        # Use conservative estimate
        estimated_ocf = df.loc[missing_ocf_mask, 'net_income'] * 0.75
        
        # Only use estimates for economically meaningful values
        valid_mask = missing_ocf_mask & (estimated_ocf.abs() > 1000)  # At least $1000
        
        if valid_mask.sum() > 0:
            df.loc[valid_mask, 'operating_cf'] = estimated_ocf[valid_mask]
            print(f"Estimated operating_cf for {valid_mask.sum()} records using 0.75 * Net Income")
    
    return df


def impute_current_ratio_components(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute current assets or liabilities if one is missing but total is available.
    Useful for improving feature engineering downstream.
    
    Returns DataFrame with improved current asset/liability data.
    """
    df = fund_df.copy()
    
    # Estimate current liabilities from ratio if current assets missing
    # Typical current ratio: 1.5-2.0, use 1.5
    missing_curr_liab = (df['current_liabilities'].isna() & 
                        df['current_assets'].notna())
    
    if missing_curr_liab.sum() > 0:
        df.loc[missing_curr_liab, 'current_liabilities'] = (
            df.loc[missing_curr_liab, 'current_assets'] / 1.5
        )
        print(f"Estimated current_liabilities for {missing_curr_liab.sum()} records")
    
    return df


def apply_all_imputation(fund_df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Apply all imputation methods in logical order.
    
    Order matters - do accounting equation first (most reliable),
    then derived metrics, then estimates.
    """
    df = fund_df.copy()
    
    if verbose:
        print("\n" + "="*60)
        print("APPLYING POST-EXTRACTION IMPUTATION")
        print("="*60)
        initial_missing = df[['equity', 'free_cashflow', 'operating_cf']].isna().sum()
        print(f"Initial missing values:")
        print(f"  - equity: {initial_missing['equity']}")
        print(f"  - free_cashflow: {initial_missing['free_cashflow']}")
        print(f"  - operating_cf: {initial_missing['operating_cf']}")
    
    # Step 1: Impute equity (highest confidence - accounting equation)
    df = impute_missing_equity(df)
    
    # Step 2: Impute free cashflow (high confidence - direct calculation)
    df = impute_missing_free_cashflow(df)
    
    # Step 3: Estimate operating CF (medium confidence - historical ratio)
    df = impute_operating_cf_from_fundamentals(df)
    
    # Step 4: Estimate current assets/liabilities (lower confidence - ratio based)
    df = impute_current_ratio_components(df)
    
    if verbose:
        final_missing = df[['equity', 'free_cashflow', 'operating_cf']].isna().sum()
        print(f"\nFinal missing values after imputation:")
        print(f"  - equity: {final_missing['equity']} (reduced by {initial_missing['equity'] - final_missing['equity']})")
        print(f"  - free_cashflow: {final_missing['free_cashflow']} (reduced by {initial_missing['free_cashflow'] - final_missing['free_cashflow']})")
        print(f"  - operating_cf: {final_missing['operating_cf']} (reduced by {initial_missing['operating_cf'] - final_missing['operating_cf']})")
        print("="*60 + "\n")
    
    return df


def main_data_validation(db_path: str = 'equity_research.db'):
    """
    Main validation and cleaning workflow.
    """
    print("\n" + "="*70)
    print("DATA INTEGRITY VALIDATION & CLEANING")
    print("="*70)
    
    conn = sqlite3.connect(db_path)
    
    # Load fundamentals
    fund = pd.read_sql("SELECT * FROM fundamentals", conn)
    print(f"\nLoaded {len(fund)} fundamental records")
    
    # Validate
    print("\nValidating fundamentals integrity...")
    report = validate_fundamentals_integrity(fund)
    print(report)
    
    # Identify gaps
    print("\nIdentifying data gaps...")
    gaps = identify_data_gaps(fund)
    for ticker, gap_list in gaps.items():
        if gap_list:
            print(f"  {ticker}: {gap_list[0]}")
    
    # Apply imputation to fill gaps
    print("\nApplying post-extraction imputation...")
    fund = apply_all_imputation(fund, verbose=True)
    
    # Clean
    print("\nCleaning fundamentals...")
    fund_clean = clean_fundamentals(fund, db_path=db_path, apply_fixes=True)
    
    # Validate cleaned data
    print("\nValidating cleaned fundamentals...")
    report_clean = validate_fundamentals_integrity(fund_clean)
    print(report_clean)
    
    # Save cleaned data back to database
    print("\nSaving cleaned fundamentals to database...")
    fund_clean.to_sql("fundamentals", conn, if_exists="replace", index=False)
    conn.commit()
    
    # Save report
    save_data_quality_report(report_clean, output_path=Path(db_path).parent / 'data_quality_report.txt')
    
    conn.close()
    
    print("\n" + "="*70)
    print("VALIDATION COMPLETE")
    print("="*70)



if __name__ == "__main__":
    main_data_validation()
