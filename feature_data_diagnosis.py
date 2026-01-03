import sqlite3
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Configuration
DB_PATH = "equity_research.db"
TABLE_NAME = "features_enhanced"
CORRELATION_THRESHOLD = 0.95
NAN_THRESHOLD_WARNING = 0.10  # 10%
NAN_THRESHOLD_CRITICAL = 0.50 # 50%
OUTPUT_DIR = "diagnostics_output"

def diagnose_database(db_path=DB_PATH):
    if not os.path.exists(db_path):
        print(f" Error: Database not found at {db_path}")
        return

    print(f"Connecting to {db_path}...")
    conn = sqlite3.connect(db_path)
    
    try:
        # Load the data
        print(f" Loading table: {TABLE_NAME}...")
        df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", conn)
        
        if df.empty:
            print(" Table is empty. No data to analyze.")
            return

        # Basic Metadata
        print("\n" + "="*60)
        print("1. BASIC METADATA")
        print("="*60)
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")
        print(f"Tickers: {df['ticker'].nunique()}")
        if 'as_of_date' in df.columns:
            print(f"Date Range: {df['as_of_date'].min()} to {df['as_of_date'].max()}")
        
        # Identify numeric columns for analysis
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # Exclude ID-like columns if they were accidentally detected as numeric
        numeric_cols = [c for c in numeric_cols if c not in ['fiscal_year', 'cik']]
        
        print(f"Numeric Features Analyzed: {len(numeric_cols)}")

        # ---------------------------------------------------------
        # 2. MISSING DATA (NaN) ANALYSIS
        # ---------------------------------------------------------
        print("\n" + "="*60)
        print("2. MISSING DATA (NaN) ANALYSIS")
        print("="*60)
        
        nan_counts = df.isnull().mean()
        high_nan_cols = nan_counts[nan_counts > NAN_THRESHOLD_WARNING].sort_values(ascending=False)
        
        if high_nan_cols.empty:
            print(" No columns exceed the missing data warning threshold.")
        else:
            print(f" Found {len(high_nan_cols)} columns with missing data > {NAN_THRESHOLD_WARNING*100}%:")
            for col, pct in high_nan_cols.items():
                status = "CRITICAL" if pct > NAN_THRESHOLD_CRITICAL else "WARNING"
                print(f"  - {col:<35} : {pct:.2%} ({status})")

        # Row-wise integrity
        rows_with_nans = df.isnull().any(axis=1).sum()
        print(f"\nRows with at least one NaN: {rows_with_nans} ({rows_with_nans/len(df):.2%})")

        # ---------------------------------------------------------
        # 3. INFINITE VALUE CHECK
        # ---------------------------------------------------------
        print("\n" + "="*60)
        print("3. INFINITE VALUE CHECK (Causes PCA Failures)")
        print("="*60)
        
        inf_counts = np.isinf(df[numeric_cols]).sum()
        inf_cols = inf_counts[inf_counts > 0]
        
        if inf_cols.empty:
            print(" No infinite values found.")
        else:
            print(f"Found infinite values in {len(inf_cols)} columns:")
            for col, count in inf_cols.items():
                print(f"  - {col:<35} : {count} infinite values")

        # ---------------------------------------------------------
        # 4. ZERO VARIANCE / CONSTANT CHECK
        # ---------------------------------------------------------
        print("\n" + "="*60)
        print("4. CONSTANT COLUMN CHECK (Causes Rank Deficiency)")
        print("="*60)
        
        # Check standard deviation (std=0 means constant)
        stds = df[numeric_cols].std()
        constant_cols = stds[stds < 1e-6].index.tolist()
        
        if not constant_cols:
            print("No constant columns found.")
        else:
            print(f" Found {len(constant_cols)} columns with near-zero variance (useless for ML):")
            for col in constant_cols:
                unique_vals = df[col].dropna().unique()
                val_sample = unique_vals[0] if len(unique_vals) > 0 else "All NaNs"
                print(f"  - {col:<35} (Constant Value: {val_sample})")

        # ---------------------------------------------------------
        # 5. CORRELATION ANALYSIS
        # ---------------------------------------------------------
        print("\n" + "="*60)
        print(f"5. HIGH CORRELATION CHECK (> {CORRELATION_THRESHOLD})")
        print("="*60)
        
        # Calculate correlation matrix
        # Drop columns that are all NaN or Constant first to avoid errors
        valid_numeric = df[numeric_cols].dropna(axis=1, how='all')
        valid_numeric = valid_numeric.drop(columns=[c for c in constant_cols if c in valid_numeric.columns])
        
        if valid_numeric.empty:
            print(" Not enough valid numeric data to compute correlations.")
        else:
            corr_matrix = valid_numeric.corr().abs()
            
            # Select upper triangle of correlation matrix
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            
            # Find index of feature columns with correlation greater than threshold
            high_corr_pairs = []
            for col in upper.columns:
                high_corr_rows = upper.index[upper[col] > CORRELATION_THRESHOLD].tolist()
                for row in high_corr_rows:
                    val = upper.loc[row, col]
                    high_corr_pairs.append((row, col, val))
            
            # Sort by correlation strength
            high_corr_pairs.sort(key=lambda x: x[2], reverse=True)
            
            if not high_corr_pairs:
                print("No highly correlated feature pairs found.")
            else:
                print(f" Found {len(high_corr_pairs)} pairs with high collinearity:")
                print(f"   (Top 20 shown)")
                for row, col, val in high_corr_pairs[:20]:
                    print(f"  - {row:<35} <--> {col:<35} : {val:.4f}")

        # ---------------------------------------------------------
        # 6. VISUALIZATION EXPORT
        # ---------------------------------------------------------
        print("\n" + "="*60)
        print("6. EXPORTING VISUALIZATIONS")
        print("="*60)
        
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
            
        # 1. Missing Data Heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
        plt.title('Missing Data Map (Yellow = Missing)')
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/missing_data_map.png")
        print(f" Saved missing data map to {OUTPUT_DIR}/missing_data_map.png")
        plt.close()

        # 2. Correlation Heatmap
        if not valid_numeric.empty:
            plt.figure(figsize=(16, 14))
            # Only plot the top 30 most correlated features if there are too many
            if valid_numeric.shape[1] > 30:
                 # Calculate variance to pick most "active" features, or just pick first 30
                 plot_cols = valid_numeric.columns[:30]
                 plot_df = valid_numeric[plot_cols]
            else:
                 plot_df = valid_numeric
                 
            sns.heatmap(plot_df.corr(), cmap='coolwarm', center=0, square=True)
            plt.title('Feature Correlation Matrix')
            plt.tight_layout()
            plt.savefig(f"{OUTPUT_DIR}/correlation_matrix.png")
            print(f"📸 Saved correlation matrix to {OUTPUT_DIR}/correlation_matrix.png")
            plt.close()

    except Exception as e:
        print(f" An error occurred during diagnostics: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()
        print("\nDone.")

if __name__ == "__main__":
    diagnose_database()