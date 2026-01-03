#!/usr/bin/env python
"""
Data Gap Optimization Script

Applies all optimizations to improve data completeness:
1. Post-extraction imputation (equity from A-L, FCF from OCF-CapEx, etc.)
2. Data validation and cleaning
3. Generates before/after metrics

Usage:
    python optimize_fundamentals_gaps.py
"""

import sqlite3
import pandas as pd
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from util.data_quality import (
    apply_all_imputation,
    validate_fundamentals_integrity,
    clean_fundamentals,
    save_data_quality_report
)

def get_db_stats(conn):
    """Get current database statistics."""
    query = """
    SELECT 
        COUNT(*) as total,
        SUM(CASE WHEN equity IS NOT NULL THEN 1 ELSE 0 END) as equity_count,
        ROUND(100.0 * SUM(CASE WHEN equity IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*), 1) as equity_pct,
        SUM(CASE WHEN operating_cf IS NOT NULL THEN 1 ELSE 0 END) as cf_count,
        ROUND(100.0 * SUM(CASE WHEN operating_cf IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*), 1) as cf_pct,
        SUM(CASE WHEN free_cashflow IS NOT NULL THEN 1 ELSE 0 END) as fcf_count,
        ROUND(100.0 * SUM(CASE WHEN free_cashflow IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*), 1) as fcf_pct
    FROM fundamentals
    """
    return pd.read_sql(query, conn).iloc[0]

def validate_imputation_sanity(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Post-optimization safety check.
    Reverts imputations that result in financial impossibilities.
    """
    df = fund_df.copy()
    
    # Rule 1: Cash cannot be negative (unless it's a specific accounting overdraft, usually 0)
    if 'cash' in df.columns:
        mask_neg_cash = df['cash'] < 0
        if mask_neg_cash.any():
            print(f"  [WARN] Reverting {mask_neg_cash.sum()} negative cash records to NaN")
            df.loc[mask_neg_cash, 'cash'] = None # Better to be missing than wrong
            
    # Rule 2: Revenue cannot be negative (usually)
    if 'revenue' in df.columns:
        mask_neg_rev = df['revenue'] < 0
        if mask_neg_rev.any():
            print(f"  [WARN] Reverting {mask_neg_rev.sum()} negative revenue records to NaN")
            df.loc[mask_neg_rev, 'revenue'] = None
            
    # Rule 3: Debt cannot be negative
    if 'debt' in df.columns:
        mask_neg_debt = df['debt'] < 0
        if mask_neg_debt.any():
            df.loc[mask_neg_debt, 'debt'] = 0 # Assume negative debt means 0 / net cash position misclassified
            
    return df

def optimize_fundamentals_database(db_path: str = 'scrape_fundamentals/fundamentals.db'):
    """
    Main optimization workflow.
    """
    print("\n" + "="*70)
    print("FUNDAMENTALS DATA GAPS OPTIMIZATION")
    print("="*70)
    
    db_path = Path(db_path)
    if not db_path.exists():
        print(f"Error: Database not found at {db_path}")
        return False
    
    conn = sqlite3.connect(str(db_path))
    
    # 1. Get baseline statistics
    print("\n[STEP 1] Analyzing current data state...")
    fund = pd.read_sql("SELECT * FROM fundamentals", conn)
    print(f"Total records: {len(fund)}")
    
    baseline = get_db_stats(conn)
    print("\nBASELINE (before optimization):")
    print(f"  Equity coverage: {baseline['equity_count']:.0f} records ({baseline['equity_pct']:.1f}%)")
    print(f"  Operating CF coverage: {baseline['cf_count']:.0f} records ({baseline['cf_pct']:.1f}%)")
    print(f"  Free cashflow coverage: {baseline['fcf_count']:.0f} records ({baseline['fcf_pct']:.1f}%)")
    
    # 2. Validate initial data
    print("\n[STEP 2] Validating initial data integrity...")
    initial_report = validate_fundamentals_integrity(fund)
    print(f"  Rows with errors: {initial_report.rows_with_errors}")
    if initial_report.consistency_issues:
        print(f"  Consistency issues: {len(initial_report.consistency_issues)}")
    
    # 3. Apply imputation
    print("\n[STEP 3] Applying post-extraction imputation...")
    fund_imputed = apply_all_imputation(fund, verbose=True)

    fund_imputed = validate_imputation_sanity(fund_imputed)
    
    # 4. Clean and validate
    print("\n[STEP 4] Cleaning and validating...")
    fund_clean = clean_fundamentals(fund_imputed, db_path=str(db_path), apply_fixes=True)
    
    # 5. Save optimized data
    print("\n[STEP 5] Saving optimized data to database...")
    fund_clean.to_sql("fundamentals", conn, if_exists="replace", index=False)
    conn.commit()
    
    # 6. Report improvements
    print("\n[STEP 6] Calculating improvements...")
    final = get_db_stats(conn)
    
    print("\n" + "="*70)
    print("OPTIMIZATION RESULTS")
    print("="*70)
    
    print("\nBEFORE Optimization:")
    print(f"  Equity coverage: {baseline['equity_count']:.0f} ({baseline['equity_pct']:.1f}%)")
    print(f"  Operating CF coverage: {baseline['cf_count']:.0f} ({baseline['cf_pct']:.1f}%)")
    print(f"  Free cashflow coverage: {baseline['fcf_count']:.0f} ({baseline['fcf_pct']:.1f}%)")
    
    print("\nAFTER Optimization:")
    print(f"  Equity coverage: {final['equity_count']:.0f} ({final['equity_pct']:.1f}%)")
    print(f"  Operating CF coverage: {final['cf_count']:.0f} ({final['cf_pct']:.1f}%)")
    print(f"  Free cashflow coverage: {final['fcf_count']:.0f} ({final['fcf_pct']:.1f}%)")
    
    print("\nIMPROVEMENTS:")
    print(f"  Equity: +{final['equity_count'] - baseline['equity_count']:.0f} records (+{final['equity_pct'] - baseline['equity_pct']:.1f}%)")
    print(f"  Operating CF: +{final['cf_count'] - baseline['cf_count']:.0f} records (+{final['cf_pct'] - baseline['cf_pct']:.1f}%)")
    print(f"  Free cashflow: +{final['fcf_count'] - baseline['fcf_count']:.0f} records (+{final['fcf_pct'] - baseline['fcf_pct']:.1f}%)")
    
    # 7. Save detailed report
    print("\n[STEP 7] Generating report...")
    final_report = validate_fundamentals_integrity(fund_clean)
    report_path = db_path.parent / 'optimization_report.txt'
    
    with open(report_path, 'w') as f:
        f.write("FUNDAMENTALS DATA GAPS OPTIMIZATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("BASELINE (Before):\n")
        f.write(f"  Total records: {baseline['total']:.0f}\n")
        f.write(f"  Equity coverage: {baseline['equity_count']:.0f} ({baseline['equity_pct']:.1f}%)\n")
        f.write(f"  Operating CF coverage: {baseline['cf_count']:.0f} ({baseline['cf_pct']:.1f}%)\n")
        f.write(f"  Free cashflow coverage: {baseline['fcf_count']:.0f} ({baseline['fcf_pct']:.1f}%)\n\n")
        
        f.write("AFTER OPTIMIZATION:\n")
        f.write(f"  Total records: {final['total']:.0f}\n")
        f.write(f"  Equity coverage: {final['equity_count']:.0f} ({final['equity_pct']:.1f}%)\n")
        f.write(f"  Operating CF coverage: {final['cf_count']:.0f} ({final['cf_pct']:.1f}%)\n")
        f.write(f"  Free cashflow coverage: {final['fcf_count']:.0f} ({final['fcf_pct']:.1f}%)\n\n")
        
        f.write("IMPROVEMENTS:\n")
        f.write(f"  Equity: +{final['equity_count'] - baseline['equity_count']:.0f} records (+{final['equity_pct'] - baseline['equity_pct']:.1f}%)\n")
        f.write(f"  Operating CF: +{final['cf_count'] - baseline['cf_count']:.0f} records (+{final['cf_pct'] - baseline['cf_pct']:.1f}%)\n")
        f.write(f"  Free cashflow: +{final['fcf_count'] - baseline['fcf_count']:.0f} records (+{final['fcf_pct'] - baseline['fcf_pct']:.1f}%)\n\n")
        
        f.write("DATA QUALITY REPORT:\n")
        f.write(str(final_report))
        f.write("\n\nRECOMMENDATIONS:\n")
        for rec in final_report.recommendations:
            f.write(f"  - {rec}\n")
    
    print(f"Report saved to: {report_path}")
    
    conn.close()
    
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE!")
    print("="*70 + "\n")
    
    return True

if __name__ == "__main__":
    success = optimize_fundamentals_database()
    sys.exit(0 if success else 1)
