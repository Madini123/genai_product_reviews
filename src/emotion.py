import pandas as pd
import torch
from transformers import pipeline
import os
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

def run_emotion_analysis(input_path="data/processed/sentiment_reviews.csv", output_path="data/processed/emotion_reviews.csv"):
    """
    Applies Hugging Face's distilroberta model to classify basic emotions.
    """
    logger.info(f"Loading data for emotion analysis from {input_path}...")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at {input_path}")
        
    df = pd.read_csv(input_path)
    
    # Check for GPU
    device = 0 if torch.cuda.is_available() else -1
    device_name = "GPU" if device == 0 else "CPU"
    logger.info(f"Initializing HF Emotion pipeline on {device_name}...")
    
    emotion_pipeline = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None, device=device)
    
    # We'll expect these 7 emotions based on the model's training
    emotions_list = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    
    # Initialize lists to store scores
    emotion_scores = {e: [] for e in emotions_list}

    logger.info("Running emotion analysis over reviews...")
    failed_count = 0
    for text in tqdm(df['Cleaned_Text'].tolist(), desc="Extracting Emotions"):
        try:
            # truncate text to roughly 400 words/tokens to prevent crashing
            truncated_text = " ".join(str(text).split()[:400])
            result = emotion_pipeline(truncated_text)[0]
            
            # The result is a list of dictionaries [{'label': 'anger', 'score': 0.12}, ...]
            score_dict = {item['label']: item['score'] for item in result}
            
            for e in emotions_list:
                emotion_scores[e].append(score_dict.get(e, 0.0))
        except Exception:
            failed_count += 1
            for e in emotions_list:
                emotion_scores[e].append(0.0)
                
    if failed_count > 0:
        logger.warning(f"Failed to process {failed_count} records.")
                
    # Append to dataframe
    for e in emotions_list:
        df[e] = emotion_scores[e]
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Emotion Analysis complete. Saved to {output_path}.")
    return output_path

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_emotion_analysis()
