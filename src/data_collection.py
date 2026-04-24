import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

def collect_data(input_path="data/raw/flipkart_product.csv.zip", output_path="data/raw/reviews.csv", sample_size=0):
    
    logger.info(f"Reading source dataset from {input_path}...")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Source file not found at {input_path}")
        
    df = pd.read_csv(input_path, compression='zip', encoding='unicode_escape')
    
    if "Review" not in df.columns or "Summary" not in df.columns:
        raise ValueError("Source file is missing either 'Review' or 'Summary' column.")
        
    df['Text'] = df['Review'].astype(str) + '. ' + df['Summary'].astype(str)
    df = df[['ProductName', 'Price', 'Rate', 'Text']].copy()
    df = df.rename(columns={'Rate': 'Score'})

    if sample_size and sample_size > 0:
        logger.info(f"Sampling {sample_size} records to optimize processing time...")
        df = df.sample(n=min(sample_size, len(df)), random_state=42).reset_index(drop=True)
    

    logger.info("Generating synthetic dates and product metadata...")
    np.random.seed(42)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)
    
    random_days = np.random.randint(0, 365, size=len(df))
    df['Date'] = [start_date + timedelta(days=int(d)) for d in random_days]
    
    df['Category'] = df['ProductName'].fillna("Unknown").apply(lambda x: x.split()[0] if isinstance(x, str) and len(x.split()) > 0 else "Unknown")
    df['Product_ID'] = "PRD-" + pd.factorize(df['ProductName'])[0].astype(str)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Data Collection complete. Saved to {output_path} with {len(df)} records.")
    return output_path

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    collect_data()
