# Customer Review Insight Miner 🔍

An interactive NLP dashboard and playground designed to ingest, filter, and extract actionable insights from customer feedback. It leverages a custom tokenized rule-based sentiment classifier and unsupervised **Latent Dirichlet Allocation (LDA)** topic modeling to cluster reviews and surface core topics in real-time.

Built as part of the **Level 2 - Public Utility Projects Portfolio**.

---

## 🚀 Key Features

1. **Flexible Ingestion System**
   * Preload a standard multi-category database (60 reviews covering Electronics, Fashion, and Home Goods) to instantly view how the algorithms behave.
   * Upload custom feedback datasets via CSV file (requires a `review_text` column and optional `rating` column) for ad-hoc batch processing.

2. **Advanced Sentiment Analytics**
   * **Rule-Based Lexicon Engine**: Tokenizes and cleans inputs, analyzing sentiment polarity scores on a range of `-1.00` to `+1.00`.
   * **Negation Lookback Logic**: Scans up to 2 preceding tokens to correctly classify negation patterns (e.g., transforming `"not good"` to Negative, or `"never failed"` to Positive).
   * **Visualization**: Interactive donut charts of sentiment proportions, alongside side-by-side Plotly bar charts of the most frequent positive and negative words (with stop words filtered out).

3. **Interactive Sentiment Sandbox**
   * Real-time testing area where you can type custom text reviews to test the classification rules.
   * Highlights matching words in real-time: **Positive Lexicon Words** are highlighted in green, **Negative Lexicon Words** in red, and **Negation Lookback Cues** in orange.

4. **Unsupervised Topic Modeling (LDA)**
   * Fits Scikit-Learn's `LatentDirichletAllocation` to cluster documents into $K$ topics.
   * Features interactive sliders to control the number of latent topics ($K$) and top terms per topic.
   * Displays keyword importances as horizontal Plotly charts, paired with the most representative comments sorted by topic probability.

5. **Premium UI/UX Design**
   * Designed with a dark glassmorphic styling system using a customized Outifit font, smooth hover micro-animations, and styled transaction logs.

---

## 📂 Repository Structure

```directory
customer-review-miner/
├── streamlit_app.py          # Main entrypoint, data ingestion, filtering, and transactions table
├── requirements.txt          # Python dependencies
├── LICENSE                   # MIT License
├── README.md                 # Project documentation
├── pages/
│   ├── 1_📊_Topic_Modeling.py   # Dynamic LDA topic modeling UI & charts
│   └── 2_🧠_Sentiment_Analysis.py # Sentiment distributions, word counts, and interactive sandbox
└── utils/
    ├── __init__.py           # Package initializer
    ├── nlp_engine.py         # Mock reviews generator, custom sentiment analyzer, and LDA model fitters
    └── styles.py             # Custom glassmorphic CSS injections & KPI card utilities
```

---

## 🛠️ Setup & Local Installation

### Prerequisites
Make sure Python 3.9+ is installed on your system.

### 1. Clone the Repository
```bash
git clone https://github.com/atmojof/customer-review-miner.git
cd customer-review-miner
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Streamlit Application
```bash
streamlit run streamlit_app.py
```

The application will launch in your default web browser (typically at `http://localhost:8501`).

---

## ⚡ Tech Stack & Architecture

* **Frontend & Dashboard**: [Streamlit](https://streamlit.io/)
* **NLP & Modeling**:
  * Sentiment Engine: Tokenized custom lexicon analyzer (zero-download footprint, fast execution).
  * Topic Modeling: `TfidfVectorizer` + `LatentDirichletAllocation` from `scikit-learn`.
* **Plotting**: [Plotly Express / Graph Objects](https://plotly.com/python/)
* **Data Processing**: Pandas and NumPy.

---

## 🎯 Recruiter Highlights

* **Zero-Download Execution Profile**: By using a ruleset and Scikit-Learn instead of large deep learning models (like SpaCy, NLTK downloads, or Transformers), the app loads instantaneously, runs entirely in-memory, and runs flawlessly on resource-constrained platforms like Streamlit Cloud.
* **State Management**: Persists uploaded files and analysis results in `st.session_state`, ensuring selections do not reset when moving between subpages.
* **Clean & Readable Codebase**: Fully modularized structure separating mathematical and NLP engines from frontend display layouts.

---

**Candidate:** FIRMAN (Analytics Engineer / Data Scientist)  
**Project Link:** [https://github.com/atmojof/customer-review-miner](https://github.com/atmojof/customer-review-miner)
