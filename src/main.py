import argparse
import os
import logging
from data_collection import collect_data
from preprocess import preprocess_data
from sentiment import run_sentiment_analysis
from emotion import run_emotion_analysis
from topic_modeling import run_topic_modeling

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="GenAI Customer Review Sentiment & Topic Modeling Pipeline")
    parser.add_argument('--step', type=str, choices=['all', 'data', 'preprocess', 'sentiment', 'emotion', 'topic'], default='all',
                        help='Which step of the pipeline to run')
    parser.add_argument('--sample_size', type=int, default=0,
                        help='Number of rows to sample from raw data to speed up NLP models (0 for all).')
    
    args = parser.parse_args()

    logger.info("Starting GenAI Customer Review Pipeline...")

    # Data Acquisition (Day 1)
    if args.step in ['all', 'data']:
        logger.info("--- Step 1: Data Acquisition ---")
        collect_data(sample_size=args.sample_size)

    # Preprocessing (Day 2)
    if args.step in ['all', 'preprocess']:
        logger.info("--- Step 2: Text Preprocessing & Cleaning ---")
        preprocess_data()

    # Sentiment Analysis (Day 3)
    if args.step in ['all', 'sentiment']:
        logger.info("--- Step 3: Sentiment Analysis Pipeline ---")
        run_sentiment_analysis()
        
    # Emotion Analysis (Day 4)
    if args.step in ['all', 'emotion']:
        logger.info("--- Step 4: Emotion Analysis Pipeline ---")
        run_emotion_analysis()

    # Topic Modeling (Day 5)
    if args.step in ['all', 'topic']:
        logger.info("--- Step 5: Topic Modeling & Clustering ---")
        run_topic_modeling()
        
    logger.info("Pipeline execution complete. Ready for Dashboarding!")

if __name__ == "__main__":
    main()
