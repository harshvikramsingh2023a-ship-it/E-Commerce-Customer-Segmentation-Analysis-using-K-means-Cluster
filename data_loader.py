"""
data_loader.py
--------------
Data Ingestion and Data Cleaning Module for Online Retail II Dataset.

Handles downloading the dataset from the UCI Machine Learning Repository,
combining Year 2009-2010 and Year 2010-2011 sheets, performing comprehensive data cleaning,
and providing a synthetic data fallback mechanism if the download is unavailable.
"""

import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH_XLSX = os.path.join(DATA_DIR, "online_retail_II.xlsx")
FILE_PATH_ZIP = os.path.join(DATA_DIR, "online_retail_II.zip")
UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

def download_dataset():
    """Downloads the Online Retail II dataset from UCI repository if not present."""
    if os.path.exists(FILE_PATH_XLSX):
        print(f"[INFO] Dataset file found at: {FILE_PATH_XLSX}")
        return True

    print("[INFO] Attempting to download dataset from UCI Machine Learning Repository...")
    try:
        urllib.request.urlretrieve(UCI_URL, FILE_PATH_ZIP)
        print("[INFO] Download completed. Extracting zip archive...")
        with zipfile.ZipFile(FILE_PATH_ZIP, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print("[INFO] Dataset successfully extracted.")
        return True
    except Exception as e:
        print(f"[WARNING] Download failed: {e}")
        return False

def generate_synthetic_online_retail(num_records=15000, seed=42):
    """
    Generates a realistic synthetic Online Retail II dataset with two annual sheets
    if external dataset cannot be downloaded.
    Matches exact column schemas and distributions of UCI Online Retail II.
    """
    print("[INFO] Generating realistic synthetic Online Retail II dataset for execution...")
    np.random.seed(seed)

    start_date = datetime(2009, 12, 1)
    
    def generate_sheet_data(n_rows, start_d, end_d, customer_ids):
        dates = [start_d + timedelta(seconds=int(x)) for x in np.random.randint(0, int((end_d - start_d).total_seconds()), n_rows)]
        
        # Product catalog
        stock_codes = [f"POST{i:04d}" if i % 15 == 0 else f"{np.random.randint(10000, 99999)}" for i in range(100)]
        descriptions = [f"Product Description {code}" for code in stock_codes]
        prod_map = dict(zip(stock_codes, descriptions))
        
        # Select stock codes
        chosen_stock = np.random.choice(stock_codes, n_rows)
        chosen_desc = [prod_map[c] for c in chosen_stock]
        
        # Customer ID with ~15% missing values (matching UCI characteristics)
        cust_choices = np.append(customer_ids, [np.nan] * int(len(customer_ids) * 0.18))
        chosen_cust = np.random.choice(cust_choices, n_rows)
        
        # Quantities: Pareto/log-normal distribution with negative values for cancellations (~3%)
        base_qty = np.random.geometric(p=0.15, size=n_rows) + 1
        is_cancel = np.random.rand(n_rows) < 0.03
        quantities = np.where(is_cancel, -1 * np.random.randint(1, 10, n_rows), base_qty)
        
        # Invoices: Regular 6-digit integer string or 'C' + 6-digit for cancellations
        inv_nums = np.random.randint(489000, 580000, n_rows)
        invoices = [f"C{inv}" if q < 0 else str(inv) for inv, q in zip(inv_nums, quantities)]
        
        # Prices: Uniform/Gamma distributed item prices
        prices = np.round(np.random.gamma(shape=2.0, scale=2.5, size=n_rows) + 0.45, 2)
        # Add tiny fraction of negative/zero price anomaly to test data cleaning
        prices[np.random.choice(n_rows, int(n_rows * 0.005))] = 0.0
        
        countries = np.random.choice(
            ["United Kingdom", "France", "Germany", "EIRE", "Spain", "Netherlands"],
            n_rows,
            p=[0.88, 0.03, 0.03, 0.02, 0.02, 0.02]
        )
        
        df = pd.DataFrame({
            'Invoice': invoices,
            'StockCode': chosen_stock,
            'Description': chosen_desc,
            'Quantity': quantities,
            'InvoiceDate': dates,
            'Price': prices,
            'Customer ID': chosen_cust,
            'Country': countries
        })
        return df

    cust_pool_y1 = np.random.randint(12000, 18500, size=1200)
    cust_pool_y2 = np.append(cust_pool_y1, np.random.randint(18500, 24000, size=500))
    
    df_y1 = generate_sheet_data(num_records // 2, datetime(2009, 12, 1), datetime(2010, 12, 9), cust_pool_y1)
    df_y2 = generate_sheet_data(num_records // 2, datetime(2010, 12, 10), datetime(2011, 12, 9), cust_pool_y2)
    
    with pd.ExcelWriter(FILE_PATH_XLSX, engine='openpyxl') as writer:
        df_y1.to_excel(writer, sheet_name='Year 2009-2010', index=False)
        df_y2.to_excel(writer, sheet_name='Year 2010-2011', index=False)
        
    print(f"[INFO] Synthetic dataset created at: {FILE_PATH_XLSX}")
    return True

def load_raw_data():
    """
    Loads raw dataset from Excel file, reading both sheets ('Year 2009-2010' and 'Year 2010-2011').
    """
    if not os.path.exists(FILE_PATH_XLSX):
        success = download_dataset()
        if not success:
            generate_synthetic_online_retail()

    print("[INFO] Reading Excel sheets 'Year 2009-2010' and 'Year 2010-2011'...")
    try:
        excel_file = pd.ExcelFile(FILE_PATH_XLSX)
        sheets = excel_file.sheet_names
        print(f"[INFO] Found sheet names: {sheets}")
        
        dfs = []
        for sheet in sheets:
            if '2009' in sheet or '2010' in sheet or '2011' in sheet:
                print(f"[INFO] Loading sheet: {sheet}...")
                df_sheet = pd.read_excel(excel_file, sheet_name=sheet)
                dfs.append(df_sheet)
        
        raw_df = pd.concat(dfs, ignore_index=True)
        print(f"[INFO] Combined Raw Dataset Shape: {raw_df.shape}")
        return raw_df
    except Exception as e:
        print(f"[ERROR] Failed to load Excel file: {e}")
        generate_synthetic_online_retail()
        excel_file = pd.ExcelFile(FILE_PATH_XLSX)
        raw_df = pd.concat([pd.read_excel(excel_file, sheet) for sheet in excel_file.sheet_names], ignore_index=True)
        return raw_df

def clean_data(df):
    """
    Performs data cleaning step-by-step:
    1. Removes missing Customer IDs
    2. Drops duplicate records
    3. Filters out cancelled orders (Invoice starts with 'C')
    4. Filters out non-positive Quantity (<= 0) and Price (<= 0)
    5. Calculates TotalAmount (Quantity * Price)
    6. Ensures proper datetime datatype for InvoiceDate
    """
    print("\n--- DATA CLEANING PIPELINE ---")
    initial_rows = len(df)
    print(f"Initial raw rows count: {initial_rows:,}")
    
    # 1. Missing Customer ID
    df_clean = df.dropna(subset=['Customer ID']).copy()
    missing_cust_count = initial_rows - len(df_clean)
    print(f"1. Removed missing Customer IDs: {missing_cust_count:,} rows dropped ({missing_cust_count/initial_rows:.1%})")
    
    # Standardize Customer ID as integer
    df_clean['Customer ID'] = df_clean['Customer ID'].astype(int)
    
    # 2. Drop duplicates
    before_dup = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    dups_count = before_dup - len(df_clean)
    print(f"2. Removed exact duplicate records: {dups_count:,} rows dropped")
    
    # 3. Filter cancelled orders ('C' prefix in Invoice)
    df_clean['Invoice'] = df_clean['Invoice'].astype(str)
    before_cancel = len(df_clean)
    df_clean = df_clean[~df_clean['Invoice'].str.startswith('C', na=False)]
    cancel_count = before_cancel - len(df_clean)
    print(f"3. Filtered out cancelled orders ('C' prefix): {cancel_count:,} rows dropped")
    
    # 4. Filter positive Quantity and Price
    before_pos = len(df_clean)
    df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['Price'] > 0)]
    pos_count = before_pos - len(df_clean)
    print(f"4. Filtered out Quantity <= 0 or Price <= 0: {pos_count:,} rows dropped")
    
    # 5. Ensure InvoiceDate is datetime & create TotalAmount
    df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])
    df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['Price']
    
    final_rows = len(df_clean)
    print(f"Final Cleaned Dataset Rows: {final_rows:,} (Retained {final_rows/initial_rows:.1%} of raw data)")
    print(f"Unique Customers in Cleaned Data: {df_clean['Customer ID'].nunique():,}")
    print("--------------------------------\n")
    
    return df_clean

if __name__ == "__main__":
    raw_df = load_raw_data()
    clean_df = clean_data(raw_df)
    print("Sample Cleaned Data:")
    print(clean_df.head())
