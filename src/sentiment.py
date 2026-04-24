import pandas as pd
import torch
from transformers import pipeline
import os
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

def run_sentiment_analysis(input_path="data/processed/cleaned_reviews.csv", output_path="data/processed/sentiment_reviews.csv"):
    """
    Applies Hugging Face's DistilBERT model to classify sentiment.
    """
    logger.info(f"Loading preprocessed data from {input_path}...")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at {input_path}")
        
    df = pd.read_csv(input_path)
    
    # Check for GPU
    device = 0 if torch.cuda.is_available() else -1
    device_name = "GPU" if device == 0 else "CPU"
    logger.info(f"Initializing HF pipeline on {device_name}...")
    
    # Initialize sentiment pipeline
    model_name = "cardiffnlp/twitter-roberta-base-sentiment"
    sentiment_pipeline = pipeline("sentiment-analysis", model=model_name, device=device)
    
    # Mapping for cardiffnlp roberta outputs
    label_map = {
        "LABEL_0": "Negative",
        "LABEL_1": "Neutral",
        "LABEL_2": "Positive"
    }
    
    logger.info("Running sentiment analysis over reviews...")
    sentiments = []
    scores = []
    
    # We use basic iteration to keep it robust and give a progress bar in console
    # The pipeline handles tokenization and inference.
    # We truncate to 512 tokens to prevent model crashes on long reviews.
    
    failed_count = 0
    for text in tqdm(df['Cleaned_Text'].tolist(), desc="Extracting Sentiment"):
        try:
            truncated_text = " ".join(str(text).split()[:400]) 
            result = sentiment_pipeline(truncated_text)[0]
            
            raw_label = result['label']
            mapped_label = label_map.get(raw_label, "UNKNOWN")
            
            sentiments.append(mapped_label)
            scores.append(result['score'])
        except Exception:
            failed_count += 1
            sentiments.append("UNKNOWN")
            scores.append(0.0)
            
    if failed_count > 0:
        logger.warning(f"Failed to process {failed_count} records.")
            
    df['sentiment_category'] = sentiments
    df['sentiment_score'] = scores
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Sentiment Analysis complete. Saved to {output_path}.")
    return output_path

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_sentiment_analysis()
