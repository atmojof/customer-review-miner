import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Add directory to path to allow importing utils correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.styles import apply_custom_css, kpi_card
from utils.nlp_engine import generate_mock_reviews, get_sentiment_score

# 1. Config Page
st.set_page_config(
    page_title="Customer Review Insight Miner",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Apply styling
apply_custom_css()

# 3. Main header
st.markdown('<div class="gradient-header">Customer Review Insight Miner</div>', unsafe_allow_html=True)
st.write(
    "Parse customer feedback datasets, classify sentiments, and automatically cluster reviews into "
    "inferred topics in real-time. Navigate using the sidebar to explore topic models or sentiment metrics."
)

# Sidebar profile details
st.sidebar.markdown("### 👤 Candidate Profile")
st.sidebar.markdown("**Name:** FIRMAN")
st.sidebar.markdown("**Role:** Analytics Engineer / Data Scientist")
st.sidebar.markdown("[GitHub Profile](https://github.com/atmojof)")

# 4. Data Ingestion
st.sidebar.markdown("### 🗂️ Data Ingestion")
data_source = st.sidebar.radio(
    "Select Feedback Source:",
    ["Use Preloaded Product Reviews", "Upload Custom Feedback CSV"]
)

df_raw = pd.DataFrame()
if data_source == "Use Preloaded Product Reviews":
    df_raw = generate_mock_reviews()
    st.info("💡 Loaded a standard mock database of 60 product reviews covering Electronics, Fashion, and Home Goods.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV:", type=["csv"])
    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            
            # Check required columns
            if "review_text" not in df_raw.columns:
                st.error("Missing column: 'review_text'. Please make sure the CSV has a column containing the text feedback.")
                df_raw = pd.DataFrame()
            else:
                if "rating" not in df_raw.columns:
                    df_raw["rating"] = 5 # default to 5 if rating column is missing
                st.success(f"Ingested {uploaded_file.name} successfully!")
        except Exception as e:
            st.error(f"Error parsing CSV: {e}")
            df_raw = pd.DataFrame()
    else:
        st.warning("Please upload a CSV file in the sidebar. Falling back to preloaded reviews.")
        df_raw = generate_mock_reviews()

if not df_raw.empty:
    # 5. Process sentiments in-memory
    @st.cache_data
    def process_sentiments(df):
        scores = []
        cats = []
        for text in df["review_text"]:
            score, cat = get_sentiment_score(str(text))
            scores.append(score)
            cats.append(cat)
        df_out = df.copy()
        df_out["sentiment_score"] = scores
        df_out["sentiment_category"] = cats
        return df_out
        
    df_processed = process_sentiments(df_raw)
    
    # Store processed DataFrame in session state so subpages can access it
    st.session_state["df_reviews"] = df_processed
    
    # 6. Sidebar Filters Console
    st.sidebar.markdown("### 🛠️ Filter Reviews")
    search_term = st.sidebar.text_input("Search Comments:", value="")
    
    sentiment_options = ["Positive", "Neutral", "Negative"]
    selected_sentiments = st.sidebar.multiselect(
        "Select Sentiments:",
        options=sentiment_options,
        default=sentiment_options
    )
    
    ratings_list = sorted(list(df_processed["rating"].unique()))
    selected_ratings = st.sidebar.multiselect(
        "Select Ratings:",
        options=ratings_list,
        default=ratings_list
    )
    
    # Filter DataFrame
    df_filtered = df_processed[
        (df_processed["sentiment_category"].isin(selected_sentiments)) &
        (df_processed["rating"].isin(selected_ratings))
    ].reset_index(drop=True)
    
    if search_term:
        df_filtered = df_filtered[
            df_filtered["review_text"].str.contains(search_term, case=False, na=False)
        ].reset_index(drop=True)
        
    # 7. Render Summary KPI Cards
    st.markdown('<div class="gradient-subheader">Feedback Overview & Search Grid</div>', unsafe_allow_html=True)
    
    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    with kpi_col1:
        kpi_card("Active Reviews Count", f"{df_filtered.shape[0]} / {df_processed.shape[0]}", delta="Matched Filters")
    with kpi_col2:
        avg_rating = df_filtered["rating"].mean() if not df_filtered.empty else 0.0
        kpi_card("Average Customer Rating", f"{avg_rating:.2f} ★", delta="Product Stars Score")
    with kpi_col3:
        net_sentiment = df_filtered["sentiment_score"].mean() if not df_filtered.empty else 0.0
        delta_label = "Positive Net Share" if net_sentiment > 0 else "Negative Net Share"
        kpi_card("Net Sentiment Score", f"{net_sentiment:+.2f}", delta=delta_label, positive=(net_sentiment >= 0))
        
    # 8. Main Table View
    st.write("### 👁️ Customer Feedback Transaction Logs")
    if df_filtered.empty:
        st.write("No reviews match the current filter criteria.")
    else:
        # Style categories
        display_df = df_filtered.copy()
        # Reorder columns for display
        display_cols = ["review_text", "rating", "sentiment_score", "sentiment_category"]
        if "category" in display_df.columns:
            display_cols.insert(1, "category")
        st.dataframe(display_df[display_cols], use_container_width=True)
        
    st.markdown("---")
    st.markdown("""
    ### 🎯 Recruiter Highlights
    * **Lexicon Sentiment Parser**: Implements token-level polarity calculation incorporating negation logic.
    * **State Conservation**: Share datasets across pages using Streamlit session state (`st.session_state`).
    """)
