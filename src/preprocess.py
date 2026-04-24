import pandas as pd
import re
import os
import logging

logger = logging.getLogger(__name__)

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Remove HTML tags like <br />
    text = re.sub(r'<.*?>', ' ', text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove special characters and numbers (keep basic punctuation and letters)
    text = re.sub(r'[^a-zA-Z\s.,!?\'"]', '', text)
    # Standardize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data(input_path="data/raw/reviews.csv", output_path="data/processed/cleaned_reviews.csv"):
    """
    Cleans unstructured text data for the NLP pipeline.
    """
    logger.info(f"Loading data for preprocessing from {input_path}...")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at {input_path}")
        
    df = pd.read_csv(input_path)
    
    logger.info("Cleaning text data...")
    # Apply text cleaning
    df['Cleaned_Text'] = df['Text'].apply(clean_text)
    
    # Drop rows where text became empty after cleaning
    initial_len = len(df)
    df = df[df['Cleaned_Text'].str.strip() != '']
    
    # Drop duplicates if any
    df = df.drop_duplicates(subset=['Cleaned_Text'])
    
    final_len = len(df)
    logger.info(f"Preprocessing complete. Dropped {initial_len - final_len} empty/duplicate rows.")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Cleaned dataset saved to {output_path}.")
    return output_path

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    preprocess_data()
