import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

def generate_mock_reviews() -> pd.DataFrame:
    """
    Generates 60 realistic customer reviews across three product categories 
    (Electronics, Fashion, Home Goods) with explicit topic word cues so 
    that LDA clustering yields highly interpretable results.
    """
    reviews = []
    
    # Topic 0: Electronics (Sound, Battery, Charging, Bluetooth)
    electronics_pos = [
        "Absolutely love this noise cancelling headphone! Sound is crystal clear and battery lasts forever.",
        "Excellent wireless earbuds. Bluetooth connection is solid and the sound is highly balanced.",
        "Amazing portable speaker. Great battery life and very loud clear audio quality.",
        "Simple to charge and the battery lasts for days. Best headphones I have purchased.",
        "Very clear sound and deep bass. Comfortable to wear for hours during calls.",
        "Perfect bluetooth connection with my phone. Highly recommend these sound systems.",
        "Great audio quality and the battery charges very fast. Worth every cent.",
        "Love the long battery life and noise cancel features. Sound is superb.",
        "Super clear sound signature. The headphone build is durable and bluetooth pairs instantly.",
        "Charging is fast and the battery standby is incredible. Great clear audio."
    ]
    electronics_neg = [
        "Terrible battery life! It stops charging after a week and connection keeps dropping.",
        "Poor sound quality, sounds muffled and cheap. Bluetooth connection is unstable.",
        "Disappointed. The battery drains in 30 minutes and the speaker audio crackles.",
        "Stopped charging after two days. Cannot connect via bluetooth anymore. Returning it.",
        "Muffled sound and very uncomfortable to wear. The battery does not hold charge.",
        "Bluetooth drops constantly. Extremely quiet audio output. Waste of money.",
        "Charging port broke immediately. Muffled bass and poor wireless range.",
        "The headphone battery is defective and will not charge. Sound drops out.",
        "Cheap plastic feel and terrible sound quality. The bluetooth is unusable.",
        "Disappointed with the audio distortion. Battery is dead and charging failed."
    ]
    
    # Topic 1: Fashion (Sizing, Fabric, Fit, Stitching)
    fashion_pos = [
        "This summer shirt fits perfectly. Very breathable fabric, color is vibrant, highly recommend.",
        "Very comfortable jeans. The material is soft and stretchy, sizing fits true.",
        "Excellent jacket. Stitches are neat and the fabric keeps me warm. Very stylish.",
        "Love the soft cotton material of this dress. Fits perfectly and washes well.",
        "True to size. Fabric is breathable and stitching is highly durable.",
        "Perfect fit for athletic builds. Material is high quality cotton and very soft.",
        "Great breathable shirt. Sizing is accurate and colors do not fade in wash.",
        "Comfortable fabric and excellent stitching. Fits perfectly around the shoulders.",
        "The material is warm and stretchy. Stylish fit and perfect sizing.",
        "Vibrant color and soft fabric. Highly recommend this comfortable shirt."
    ]
    fashion_neg = [
        "Poor quality material. The stitches started tearing after the first wash, way too small.",
        "Terrible fit. Sizing is completely off, it feels tight and fabric is rough.",
        "The jacket stitching is coming undone. Material feels cheap and synthetic. Dissatisfied.",
        "Shrank significantly in the first wash. Fabric is thin and sizing is too short.",
        "Rough fabric and poor stitching. The seams tore immediately. Not comfortable.",
        "Incorrect sizing. Fabric feels cheap and plastic-like. Returning this shirt.",
        "Jeans are way too small. Stitching is loose and material is stiff.",
        "Cheap scratchy material and sizing is wrong. The seams are already tearing.",
        "Rough fabric, synthetic material, and poor fit. Tearing after one wash.",
        "Stitches are loose and the sizing is way too large. Dissatisfied with fabric."
    ]
    
    # Topic 2: Home Goods (Delivery, Packaging, Damage, Assembly)
    home_pos = [
        "Very sturdy coffee table. Setup was a breeze, took only 10 minutes to assemble. Happy!",
        "Excellent packaging. The bookshelf arrived quickly with no scratches, easy assembly.",
        "Beautiful dining chair. Very sturdy build and setup instructions were clear.",
        "Arrived fast and well packaged. Sturdy material and looks great in my room.",
        "Simple assembly and very sturdy frame. Highly satisfied with this purchase.",
        "Packaged perfectly, arrived on time. Assembly took only minutes and looks sturdy.",
        "Sturdy desk, quick delivery. Setup was straightforward with all tools included.",
        "Arrived in pristine packaging. Sturdy build and setup was extremely simple.",
        "Fast shipping, easy assembly. Frame is sturdy and matches description.",
        "Well packaged bookshelf. Assembly was fast and build is solid and sturdy."
    ]
    home_neg = [
        "Damaged on arrival. The wood is chipped and one leg is shorter. Packaging was torn.",
        "Missing assembly screws. The frame is shaky, box arrived broken. Extremely dissatisfied.",
        "Slow shipping and arrived damaged. Wood is cracked and paint is chipped.",
        "Broken pieces inside. The packaging was smashed and setup instructions were missing.",
        "Frame is shaky and arrived with severe scratches. Broken box on delivery.",
        "Poor packaging, item damaged during transport. Cracked surface and bent legs.",
        "Arrived a week late. Missing tools for assembly and frame is cracked. Disappointed.",
        "Smashed packaging, chipped wood, and shaky assembly. Returning this item.",
        "Chipped surface and broken parts on arrival. Shaky frame and slow delivery.",
        "Dissatisfied. The table arrived damaged, cracked corner, and package was destroyed."
    ]
    
    # Add records
    for txt in electronics_pos:
        reviews.append({"review_text": txt, "category": "Electronics", "rating": 5})
    for txt in electronics_neg:
        reviews.append({"review_text": txt, "category": "Electronics", "rating": 1})
    for txt in fashion_pos:
        reviews.append({"review_text": txt, "category": "Fashion", "rating": 5})
    for txt in fashion_neg:
        reviews.append({"review_text": txt, "category": "Fashion", "rating": 1})
    for txt in home_pos:
        reviews.append({"review_text": txt, "category": "Home Goods", "rating": 5})
    for txt in home_neg:
        reviews.append({"review_text": txt, "category": "Home Goods", "rating": 1})
        
    return pd.DataFrame(reviews)

def get_sentiment_score(text: str) -> tuple:
    """
    Computes a lexicon-based sentiment score from -1.0 to 1.0.
    Handles standard tokenized negations (e.g. 'not good' -> negative).
    
    Returns:
    - (score: float, category: str)
    """
    positive_words = {
        'love', 'excellent', 'great', 'good', 'perfect', 'awesome', 'sturdy', 
        'vibrant', 'happy', 'best', 'clear', 'breathable', 'comfortable', 'nice', 
        'friendly', 'fast', 'solid', 'superb', 'pristine', 'stylish', 'durable'
    }
    negative_words = {
        'bad', 'terrible', 'worst', 'poor', 'cheap', 'broke', 'chipped', 'return', 
        'waste', 'slow', 'defect', 'drop', 'fail', 'tear', 'disappointed', 
        'dissatisfied', 'muffled', 'defective', 'unstable', 'rough', 'shaky',
        'cracked', 'broken', 'bent', 'damaged', 'distort', 'drains', 'tore'
    }
    negations = {'not', 'no', 'never', 'dont', 'doesnt', 'wasnt', 'cant', 'without'}
    
    # Tokenize and clean text
    words = re.findall(r'\b\w+\b', text.lower())
    
    if not words:
        return 0.0, "Neutral"
        
    score = 0
    pos_count = 0
    neg_count = 0
    
    for idx, word in enumerate(words):
        # Check if preceding words contain a negation
        has_negation = False
        # Look back up to 2 words
        for lookback in range(1, 3):
            if idx - lookback >= 0:
                if words[idx - lookback] in negations:
                    has_negation = True
                    break
                    
        if word in positive_words:
            if has_negation:
                neg_count += 1
            else:
                pos_count += 1
        elif word in negative_words:
            if has_negation:
                pos_count += 1
            else:
                neg_count += 1
                
    total_hits = pos_count + neg_count
    if total_hits > 0:
        raw_score = (pos_count - neg_count) / total_hits
    else:
        raw_score = 0.0
        
    # Classify category
    if raw_score > 0.05:
        category = "Positive"
    elif raw_score < -0.05:
        category = "Negative"
    else:
        category = "Neutral"
        
    return round(raw_score, 2), category

def extract_topics_lda(texts: list, n_topics: int = 3, n_top_words: int = 8) -> tuple:
    """
    Fits TF-IDF and Latent Dirichlet Allocation (LDA) models to identify topics in texts.
    
    Returns:
    - topic_words: dict mapping topic index to list of top words
    - doc_topics: 2D array of document-topic probabilities
    - feature_names: List of vocabulary terms
    """
    # Exclude common pronouns and prepositions (English stop words)
    vectorizer = TfidfVectorizer(stop_words='english', max_features=500, min_df=2)
    dtm = vectorizer.fit_transform(texts)
    
    # Fit Latent Dirichlet Allocation
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
    doc_topics = lda.fit_transform(dtm)
    
    # Get top terms per topic
    feature_names = vectorizer.get_feature_names_out()
    topic_words = {}
    
    for topic_idx, topic in enumerate(lda.components_):
        top_indices = topic.argsort()[:-n_top_words - 1:-1]
        topic_words[topic_idx] = [(feature_names[i], float(topic[i])) for i in top_indices]
        
    return topic_words, doc_topics, feature_names
