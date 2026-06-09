import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.styles import apply_custom_css, kpi_card
from utils.nlp_engine import generate_mock_reviews, get_sentiment_score, extract_topics_lda

apply_custom_css()

st.markdown('<div class="gradient-header">Unsupervised Topic Modeling (LDA)</div>', unsafe_allow_html=True)
st.write(
    "Discover latent themes in customer feedback using Latent Dirichlet Allocation (LDA). "
    "Select the number of topics to fit the statistical model dynamically."
)

# Fallback: check session state
if "df_reviews" not in st.session_state:
    df_raw = generate_mock_reviews()
    # Apply sentiment scoring
    scores = []
    cats = []
    for text in df_raw["review_text"]:
        score, cat = get_sentiment_score(str(text))
        scores.append(score)
        cats.append(cat)
    df_raw["sentiment_score"] = scores
    df_raw["sentiment_category"] = cats
    st.session_state["df_reviews"] = df_raw

df_reviews = st.session_state["df_reviews"]

# 1. Model Configuration Controls
st.sidebar.markdown("### 🧠 Model Parameters")
n_topics = st.sidebar.slider("Number of Latent Topics (K):", min_value=2, max_value=5, value=3)
n_top_words = st.sidebar.slider("Top Keywords per Topic:", min_value=5, max_value=12, value=8)

if df_reviews.empty:
    st.warning("No reviews found. Please upload data on the home page.")
else:
    # 2. Extract LDA Topics
    texts_list = df_reviews["review_text"].astype(str).tolist()
    
    with st.spinner("Fitting Latent Dirichlet Allocation model..."):
        topic_words, doc_topics, feature_names = extract_topics_lda(
            texts_list, 
            n_topics=n_topics, 
            n_top_words=n_top_words
        )
        
    # 3. Associate reviews with their dominant topic
    dominant_topics = np.argmax(doc_topics, axis=1)
    topic_probs = np.max(doc_topics, axis=1)
    
    df_topics = df_reviews.copy()
    df_topics["dominant_topic"] = dominant_topics
    df_topics["topic_probability"] = topic_probs
    
    # 4. Render Tabs for Topics
    tabs = st.tabs([f"📂 Topic {i + 1}" for i in range(n_topics)])
    
    for i, tab in enumerate(tabs):
        with tab:
            col_chart, col_data = st.columns([1, 1])
            
            # Retrieve keywords and weights
            keywords_data = topic_words[i]
            words = [item[0] for item in keywords_data]
            weights = [item[1] for item in keywords_data]
            
            # Sort for horizontal bar plot (descending upwards)
            words_rev = words[::-1]
            weights_rev = weights[::-1]
            
            with col_chart:
                st.markdown(f"#### 🏷️ Topic {i + 1} Term Importance")
                
                # Plotly Horizontal Bar
                fig_bar = go.Figure(go.Bar(
                    x=weights_rev,
                    y=words_rev,
                    orientation='h',
                    marker_color="rgba(0, 198, 255, 0.85)",
                    marker_line=dict(color="#00c6ff", width=1)
                ))
                fig_bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#ffffff",
                    height=300 + (n_top_words * 10),
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Term Relevance Weight"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
                )
                st.plotly_chart(fig_bar, use_container_width=True)
                
            with col_data:
                st.markdown(f"#### 💬 Most Representative Reviews")
                
                # Filter and sort reviews by probability of belonging to this topic
                df_topic_reviews = df_topics[df_topics["dominant_topic"] == i].sort_values(
                    by="topic_probability", 
                    ascending=False
                ).reset_index(drop=True)
                
                if df_topic_reviews.empty:
                    st.write("No reviews classified under this topic cluster.")
                else:
                    # Render sample reviews in clean styled blocks
                    for idx, row in df_topic_reviews.head(5).iterrows():
                        st.markdown(f"""
                            <div class="card-container">
                                <p style="font-size:0.9rem; margin-bottom:4px;"><strong>Category:</strong> {row.get('category', 'General')} | <strong>Rating:</strong> {row['rating']} ★ | <strong>Score:</strong> {row['sentiment_category']} ({row['sentiment_score']})</p>
                                <p style="font-style:italic; font-size:0.95rem; color:#8892b0;">"{row['review_text']}"</p>
                                <p style="font-size:0.8rem; margin-top:4px; text-align:right; color:#00e676;">Topic Fit Probability: {row['topic_probability']*100:.1f}%</p>
                            </div>
                        """, unsafe_allow_html=True)
                        
    st.markdown("---")
    st.markdown("""
    ### 🧠 Methodology Breakdown
    * **Latent Dirichlet Allocation (LDA)**: A generative probabilistic model that assumes documents are mixtures of topics, and topics are mixtures of words. 
    * **Cross-Tabulation**: Slices the corpus using the dominant topic parameter derived from document-topic probability matrices.
    """)
