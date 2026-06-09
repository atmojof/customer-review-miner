import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from collections import Counter
import re
import os
import sys

# Add parent directory to path to allow importing utils correctly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.styles import apply_custom_css, kpi_card
from utils.nlp_engine import generate_mock_reviews, get_sentiment_score

# Apply custom dark style
apply_custom_css()

st.markdown('<div class="gradient-header">Sentiment Analysis Dashboard</div>', unsafe_allow_html=True)
st.write(
    "Explore the distributions of sentiment scores across categories, discover common positive and negative terminology, "
    "and test the parser using the real-time sentiment sandbox below."
)

# Fallback: check session state and populate if needed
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

# Sidebar profile details
st.sidebar.markdown("### 👤 Candidate Profile")
st.sidebar.markdown("**Name:** FIRMAN")
st.sidebar.markdown("**Role:** Analytics Engineer / Data Scientist")
st.sidebar.markdown("[GitHub Profile](https://github.com/atmojof)")

if df_reviews.empty:
    st.warning("⚠️ No customer reviews found. Please upload or preload data from the main page.")
else:
    # 1. Summary Metrics
    total_reviews = df_reviews.shape[0]
    pos_reviews = df_reviews[df_reviews["sentiment_category"] == "Positive"].shape[0]
    neg_reviews = df_reviews[df_reviews["sentiment_category"] == "Negative"].shape[0]
    neu_reviews = df_reviews[df_reviews["sentiment_category"] == "Neutral"].shape[0]
    
    pos_pct = (pos_reviews / total_reviews) * 100 if total_reviews > 0 else 0.0
    neg_pct = (neg_reviews / total_reviews) * 100 if total_reviews > 0 else 0.0
    
    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
    with col_kpi1:
        kpi_card("Positive Share", f"{pos_pct:.1f}%", f"{pos_reviews} Reviews", positive=True)
    with col_kpi2:
        kpi_card("Negative Share", f"{neg_pct:.1f}%", f"{neg_reviews} Reviews", positive=False)
    with col_kpi3:
        avg_score = df_reviews["sentiment_score"].mean()
        kpi_card("Overall Polarity", f"{avg_score:+.2f}", "Avg Lexicon Score", positive=(avg_score >= 0))
        
    # 2. Charts Section
    col_donut, col_word_freq = st.columns([2, 3])
    
    with col_donut:
        st.markdown("#### 🍩 Sentiment Distribution")
        
        labels = ['Positive', 'Neutral', 'Negative']
        values = [pos_reviews, neu_reviews, neg_reviews]
        colors = ['#00e676', '#8892b0', '#ff1744']
        
        fig_donut = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            hole=.5,
            marker=dict(colors=colors, line=dict(color='#0e1117', width=2)),
            textinfo='percent+label',
            hoverinfo='label+value'
        )])
        
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ffffff",
            showlegend=False,
            height=320,
            margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(fig_donut, use_container_width=True)
        
    with col_word_freq:
        st.markdown("#### 📊 Most Frequent Terms by Sentiment")
        
        # English stop words
        stop_words = {
            'the', 'and', 'a', 'of', 'to', 'is', 'in', 'it', 'this', 'that', 'was', 'for', 
            'with', 'on', 'as', 'at', 'by', 'an', 'be', 'or', 'are', 'from', 'your', 'my', 
            'you', 'i', 'we', 'they', 'he', 'she', 'but', 'so', 'very', 'about', 'would', 
            'will', 'can', 'if', 'this', 'our', 'us', 'me', 'them', 'my', 'mine', 'all', 
            'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 
            'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 
            'just', 'should', 'now', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing'
        }
        
        # Word frequency extraction helper
        def get_word_frequencies(df_subset):
            words_list = []
            for text in df_subset["review_text"]:
                cleaned = re.findall(r'\b\w+\b', str(text).lower())
                words_list.extend([w for w in cleaned if w not in stop_words and len(w) > 2])
            return Counter(words_list).most_common(8)
            
        pos_freq = get_word_frequencies(df_reviews[df_reviews["sentiment_category"] == "Positive"])
        neg_freq = get_word_frequencies(df_reviews[df_reviews["sentiment_category"] == "Negative"])
        
        tabs_freq = st.tabs(["🟢 Positive Words", "🔴 Negative Words"])
        
        with tabs_freq[0]:
            if not pos_freq:
                st.write("Not enough Positive reviews to extract word counts.")
            else:
                words_pos = [item[0] for item in pos_freq][::-1]
                counts_pos = [item[1] for item in pos_freq][::-1]
                
                fig_pos = go.Figure(go.Bar(
                    x=counts_pos,
                    y=words_pos,
                    orientation='h',
                    marker_color="#00e676",
                    marker_line=dict(color="#00c853", width=1)
                ))
                fig_pos.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#ffffff",
                    height=240,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Frequency Count"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
                )
                st.plotly_chart(fig_pos, use_container_width=True)
                
        with tabs_freq[1]:
            if not neg_freq:
                st.write("Not enough Negative reviews to extract word counts.")
            else:
                words_neg = [item[0] for item in neg_freq][::-1]
                counts_neg = [item[1] for item in neg_freq][::-1]
                
                fig_neg = go.Figure(go.Bar(
                    x=counts_neg,
                    y=words_neg,
                    orientation='h',
                    marker_color="#ff1744",
                    marker_line=dict(color="#d50000", width=1)
                ))
                fig_neg.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#ffffff",
                    height=240,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Frequency Count"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
                )
                st.plotly_chart(fig_neg, use_container_width=True)

    st.markdown("---")
    
    # 3. Interactive Sandbox
    st.markdown('<div class="gradient-subheader">🧠 Interactive Sentiment Sandbox</div>', unsafe_allow_html=True)
    st.write(
        "Type or paste any custom customer review below to test the lexicon-based parser in real-time. "
        "The model parses negations (e.g. 'not good') and returns the dynamic polarity score."
    )
    
    user_input = st.text_area(
        "Enter test feedback review:",
        value="The bluetooth headphones were not bad, but the charging speed was very slow and disappointing.",
        height=100
    )
    
    if user_input.strip() == "":
        st.info("Please enter some text to begin validation.")
    else:
        # Get sentiment parameters
        score, category = get_sentiment_score(user_input)
        
        # Design a dynamic layout for sandbox output
        sand_col1, sand_col2 = st.columns([2, 1])
        
        with sand_col1:
            st.markdown("##### 🔍 Token Parsing Highlights")
            
            # Helper function to highlight keywords
            def highlight_tokens(text: str) -> str:
                # Lexicon list from nlp_engine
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
                
                # Split words keeping word boundaries and punctuation
                tokens = re.split(r'(\b\w+\b)', text)
                highlighted = []
                
                for token in tokens:
                    token_lower = token.lower()
                    if token_lower in positive_words:
                        highlighted.append(f'<span style="color:#00e676; font-weight:bold; border-bottom:1px dashed #00e676;">{token}</span>')
                    elif token_lower in negative_words:
                        highlighted.append(f'<span style="color:#ff1744; font-weight:bold; border-bottom:1px dashed #ff1744;">{token}</span>')
                    elif token_lower in negations:
                        highlighted.append(f'<span style="color:#ff9100; font-weight:bold;">{token}</span>')
                    else:
                        highlighted.append(token)
                return "".join(highlighted)
                
            highlighted_html = highlight_tokens(user_input)
            
            # Print marked up string
            st.markdown(f"""
                <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08); 
                            border-radius: 8px; padding: 16px; min-height: 80px; font-size: 1.1rem; line-height: 1.6;">
                    {highlighted_html}
                </div>
            """, unsafe_allow_html=True)
            
            # Highlight legends
            st.markdown("""
                <div style="margin-top: 10px; font-size: 0.85rem; color: #8892b0;">
                    <span style="display:inline-block; width:12px; height:12px; background-color:#00e676; border-radius:3px; margin-right:4px; vertical-align:middle;"></span> Positive Lexicon Word &nbsp;&nbsp;&nbsp;&nbsp;
                    <span style="display:inline-block; width:12px; height:12px; background-color:#ff1744; border-radius:3px; margin-right:4px; vertical-align:middle;"></span> Negative Lexicon Word &nbsp;&nbsp;&nbsp;&nbsp;
                    <span style="display:inline-block; width:12px; height:12px; background-color:#ff9100; border-radius:3px; margin-right:4px; vertical-align:middle;"></span> Negation Lookback Cue
                </div>
            """, unsafe_allow_html=True)
            
        with sand_col2:
            st.markdown("##### 📈 Analysis Output")
            
            # Display result container
            card_color = "#00e676" if category == "Positive" else "#ff1744" if category == "Negative" else "#8892b0"
            st.markdown(f"""
                <div style="background: rgba(17, 25, 40, 0.75); border: 1px solid rgba(255, 255, 255, 0.1); 
                            border-radius: 12px; padding: 16px; text-align: center;">
                    <div style="color:#8892b0; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px; font-weight:600;">Prediction</div>
                    <div style="font-size:2rem; font-weight:800; color:{card_color}; margin: 8px 0px;">{category}</div>
                    <div style="color:#ffffff; font-size:1.1rem; font-weight:600;">Score: {score:+.2f}</div>
                    <div style="font-size:0.75rem; color:#8892b0; margin-top:8px;">Range: -1.00 (Extreme Neg) to +1.00 (Extreme Pos)</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Draw simple progress bar
            # Normalize -1.0 to 1.0 to 0.0 to 1.0
            norm_score = (score + 1.0) / 2.0
            st.progress(norm_score)
            
    st.markdown("---")
    st.markdown("""
    ### 🎯 Tech Stack Details
    * **Lexicon-Based Rule Engine**: Uses a curated dictionary of highly descriptive review adjectives, cross-referenced at evaluation time.
    * **Plotly Pie & Bar Charts**: Configured with full layout color overrides to blend with the dark glassmorphic styling system.
    """)
