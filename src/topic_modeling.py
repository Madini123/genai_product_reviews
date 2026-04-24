import pandas as pd
import os
import logging
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

def run_topic_modeling(input_path="data/processed/emotion_reviews.csv", output_path="data/final/enriched_reviews_for_dashboard.csv"):
    """
    Applying BERTopic with all-mpnet-base-v2 for advanced topic modeling.
    """
    logger.info(f"Loading data for topic modeling from {input_path}...")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at {input_path}")
        
    df = pd.read_csv(input_path)
   
    texts = df['Cleaned_Text'].fillna("").tolist()
    
    logger.info("Initializing SentenceTransformer (all-mpnet-base-v2)...")
    sentence_model = SentenceTransformer("all-mpnet-base-v2")
    
    logger.info("Initializing BERTopic...")
    
    topic_model = BERTopic(embedding_model=sentence_model, verbose=True)
    
    logger.info("Fitting BERTopic model and extracting topics. This may take some time...")
    try:
        topics, probs = topic_model.fit_transform(texts)
    except Exception as e:
        logger.error(f"Failed during BERTopic fit_transform: {e}")
        topics = [-1] * len(texts) # Assigning outlier topic heavily if it fails
    
    
    topic_info = topic_model.get_topic_info()

    topic_mapping = {}
    for _, row in topic_info.iterrows():
        topic_id = row['Topic']
        raw_name = row['Name']
        parts = raw_name.split('_')
        
        if len(parts) > 1 and (parts[0].isdigit() or parts[0] == '-1'):
        
            clean_name = ", ".join(parts[1:4]).title()
        else:
            clean_name = raw_name
            
        topic_mapping[topic_id] = clean_name
    
    logger.info("Mapping extracted topics to clear labels...")
    dominant_topics = []
    for t in topics:
        if t == -1:
            dominant_topics.append("Outlier (No clear topic)")
        else:
            dominant_topics.append(topic_mapping.get(t, f"Topic_{t}"))
            
    df['dominant_topic'] = dominant_topics
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Topic Modeling complete. Final dataset saved to {output_path}.")
    return output_path

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_topic_modeling()
