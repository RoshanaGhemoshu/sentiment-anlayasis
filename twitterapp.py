# ------------------------------------------------------------
# ENHANCED SENTIMENT ANALYSIS WEB APP FOR TWITTER DATA
# ------------------------------------------------------------
import streamlit as st
import re
import string
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from io import BytesIO

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #1DA1F2 0%, #667eea 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .sentiment-card {
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 5px solid;
    }
    .positive-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-left-color: #4CAF50;
    }
    .negative-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border-left-color: #F44336;
    }
    .neutral-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        border-left-color: #2196F3;
    }
    .metric-container {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .twitter-blue {
        color: #1DA1F2;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# SESSION STATE INITIALIZATION
# ------------------------------------------------------------
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'history' not in st.session_state:
    st.session_state.history = []
if 'example_text' not in st.session_state:
    st.session_state.example_text = ""
if 'dataset_loaded' not in st.session_state:
    st.session_state.dataset_loaded = False

# ------------------------------------------------------------
# TEXT PREPROCESSING FUNCTION
# ------------------------------------------------------------
def clean_tweet_text(text):
    """
    Clean tweet text for sentiment analysis
    """
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Remove mentions and hashtags but keep the text
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    
    # Remove punctuation and numbers
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text.strip()

# ------------------------------------------------------------
# SENTIMENT MAPPING FUNCTIONS - CORRECTED VERSION
# ------------------------------------------------------------
def map_sentiment(label):
    """
    Map numeric sentiment labels to text categories - CORRECTED
    """
    label = str(label).strip()
    if label in ['-1', '-1.0']:
        return 'Negative'
    elif label in ['1', '1.0']:
        return 'Positive'
    else:  # 0 or any other value
        return 'Neutral'

def get_sentiment_display_info(prediction):
    """
    Get display information for sentiment - CORRECTED VERSION
    """
    # Convert prediction to string and handle numeric mapping
    pred_str = str(prediction).strip()
    
    if pred_str in ['1', '1.0']:
        return "Positive", "😊", "positive-card", "#4CAF50"
    elif pred_str in ['-1', '-1.0']:
        return "Negative", "😡", "negative-card", "#F44336"
    else:  # 0, 0.0 or any other value
        return "Neutral", "😐", "neutral-card", "#2196F3"

# ------------------------------------------------------------
# VISUALIZATION FUNCTIONS (using matplotlib)
# ------------------------------------------------------------
def create_bar_chart(labels, values, title, colors=None):
    """Create a bar chart using matplotlib"""
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, values, color=colors)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

def create_pie_chart(labels, sizes, title, colors=None):
    """Create a pie chart using matplotlib"""
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                      colors=colors, startangle=90)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Improve text appearance
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    return fig

def create_line_chart(x_data, y_data, labels, title):
    """Create a line chart using matplotlib"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Define colors for different sentiments
    color_map = {'Positive': '#4CAF50', 'Negative': '#F44336', 'Neutral': '#2196F3'}
    
    for label in set(labels):
        mask = [l == label for l in labels]
        ax.plot([x_data[i] for i in range(len(x_data)) if mask[i]],
                [y_data[i] for i in range(len(y_data)) if mask[i]],
                label=label, marker='o', color=color_map.get(label, '#666666'))
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Analysis Number')
    ax.set_ylabel('Confidence (%)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/144/000000/twitter.png", width=100)
    st.title("🐦 Twitter Sentiment Analysis")
    
    # Model training section
    st.subheader("📊 Model Training")
    
    # Use the provided dataset
    if not st.session_state.dataset_loaded:
        if st.button("📥 Load Twitter Dataset", use_container_width=True):
            try:
                # Load the dataset from the provided content
                data = pd.read_csv('Twitter_Data.csv')
                st.session_state.dataset = data
                st.session_state.dataset_loaded = True
                st.success(f"✅ Loaded {len(data)} tweets")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error loading dataset: {str(e)}")
    
    if st.session_state.dataset_loaded:
        data = st.session_state.dataset
        st.success(f"✅ Dataset loaded: {len(data)} tweets")
        
        # Show dataset info
        with st.expander("📋 Dataset Info"):
            st.write(f"**Columns:** {list(data.columns)}")
            st.write(f"**Text column:** clean_text")
            st.write(f"**Sentiment column:** category")
            
            # Show sentiment distribution
            sentiment_counts = data['category'].value_counts()
            st.write("**Sentiment distribution:**")
            for sentiment, count in sentiment_counts.items():
                sentiment_name = map_sentiment(sentiment)
                st.write(f"- {sentiment_name} ({sentiment}): {count} tweets")
        
        if st.button("🚀 Train Model", use_container_width=True, type="primary"):
            with st.spinner("Training model on Twitter data..."):
                try:
                    # Clean the data
                    data_clean = data.dropna(subset=['clean_text', 'category'])
                    
                    # Apply text cleaning
                    data_clean['cleaned_text'] = data_clean['clean_text'].apply(clean_tweet_text)
                    
                    # Remove empty texts after cleaning
                    data_clean = data_clean[data_clean['cleaned_text'].str.len() > 0]
                    
                    st.write(f"**Training on:** {len(data_clean)} tweets")
                    
                    # Show cleaned distribution using matplotlib
                    sentiment_dist = data_clean['category'].value_counts()
                    sentiment_names = [map_sentiment(str(x)) for x in sentiment_dist.index]
                    colors = ['#4CAF50' if name == 'Positive' else '#F44336' if name == 'Negative' else '#2196F3' 
                             for name in sentiment_names]
                    
                    fig_dist = create_bar_chart(sentiment_names, sentiment_dist.values, 
                                              "Training Data Distribution", colors)
                    st.pyplot(fig_dist)
                    plt.close()
                    
                    # Prepare features and labels
                    X = data_clean['cleaned_text']
                    y = data_clean['category'].astype(str)
                    
                    # Train-test split
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y
                    )
                    
                    # TF-IDF Vectorizer
                    vectorizer = TfidfVectorizer(
                        max_features=5000, 
                        stop_words='english',
                        ngram_range=(1, 2)
                    )
                    X_train_tfidf = vectorizer.fit_transform(X_train)
                    X_test_tfidf = vectorizer.transform(X_test)
                    
                    # Train model
                    model = LogisticRegression(max_iter=1000, random_state=42)
                    model.fit(X_train_tfidf, y_train)
                    
                    # Calculate accuracy
                    train_accuracy = accuracy_score(y_train, model.predict(X_train_tfidf))
                    test_accuracy = accuracy_score(y_test, model.predict(X_test_tfidf))
                    
                    # Store in session state
                    st.session_state.model = model
                    st.session_state.vectorizer = vectorizer
                    st.session_state.model_trained = True
                    st.session_state.train_accuracy = train_accuracy
                    st.session_state.test_accuracy = test_accuracy
                    st.session_state.unique_labels = sorted(y.unique())
                    st.session_state.label_mapping = {
                        str(label): map_sentiment(label) for label in st.session_state.unique_labels
                    }
                    
                    # Show performance
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Training Accuracy", f"{train_accuracy*100:.2f}%")
                    with col2:
                        st.metric("Testing Accuracy", f"{test_accuracy*100:.2f}%")
                    
                    st.success("✅ Model trained successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Training error: {str(e)}")
    
    st.markdown("---")
    
    # Analysis history
    st.subheader("📜 Analysis History")
    if st.session_state.history:
        st.write(f"Total analyses: {len(st.session_state.history)}")
        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No analyses yet")
    
    st.markdown("---")
    st.markdown("### About")
    st.info("""
    This app analyzes sentiment in tweets using machine learning. 
    The model is trained on Twitter data with three sentiment classes:
    - 😊 Positive (1)
    - 😡 Negative (-1) 
    - 😐 Neutral (0)
    """)

# ------------------------------------------------------------
# MAIN CONTENT
# ------------------------------------------------------------

# Header
st.markdown('<h1 class="main-header">🐦 Twitter Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Analyze emotions in tweets with AI-powered sentiment detection</p>', unsafe_allow_html=True)

# Check if model is trained
if not st.session_state.model_trained:
    if not st.session_state.dataset_loaded:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.warning("⚠️ Please load the Twitter dataset using the sidebar first.")
            
            # Show dataset preview
            st.subheader("📋 Twitter Dataset Preview")
            st.write("The dataset contains tweets with sentiment labels:")
            st.write("- **-1**: Negative sentiment")
            st.write("- **0**: Neutral sentiment") 
            st.write("- **1**: Positive sentiment")
            
            # Create example dataframe
            example_data = {
                'clean_text': [
                    "I love this product! It's amazing!",
                    "This is terrible, worst experience ever",
                    "The weather is okay today",
                    "Great service and fast delivery!",
                    "Very disappointed with the quality"
                ],
                'category': [1, -1, 0, 1, -1]
            }
            example_df = pd.DataFrame(example_data)
            st.dataframe(example_df, use_container_width=True)
        
        with col2:
            st.subheader("💡 How It Works")
            st.write("""
            1. **Load Dataset** - Click the button in sidebar
            2. **Train Model** - Train on Twitter data
            3. **Analyze** - Test on new tweets
            4. **Visualize** - See results and statistics
            """)
            
            st.image("https://img.icons8.com/color/200/000000/twitter.png", width=150)
    
    else:
        st.info("📊 Dataset loaded! Click 'Train Model' in the sidebar to start training.")
        
else:
    # Create tabs for different features
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Analyze Tweets", "📊 Batch Analysis", "📈 Statistics", "🎯 Model Performance"])

    # TAB 1: SINGLE TWEET ANALYSIS
    with tab1:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("🐦 Analyze Single Tweet")
            
            # Use session state value if an example was clicked
            default_value = st.session_state.example_text if st.session_state.example_text else ""
            
            user_input = st.text_area(
                "Enter your tweet:",
                value=default_value,
                height=120,
                placeholder="Example: Just had the best coffee ever! ☕️ #happy",
                key="single_input"
            )
            
            col_btn1, col_btn2 = st.columns([1, 1])
            with col_btn1:
                analyze_btn = st.button("🔍 Analyze Tweet", use_container_width=True, type="primary")
            with col_btn2:
                if st.button("🗑️ Clear", use_container_width=True):
                    st.session_state.example_text = ""
                    st.rerun()
            
            if analyze_btn:
                if user_input.strip() == "":
                    st.warning("⚠️ Please enter a tweet to analyze.")
                else:
                    # Clean and predict
                    text_clean = clean_tweet_text(user_input)
                    
                    if len(text_clean) < 3:
                        st.error("❌ Text too short after cleaning. Please enter a meaningful tweet.")
                    else:
                        text_vector = st.session_state.vectorizer.transform([text_clean])
                        prediction = st.session_state.model.predict(text_vector)[0]
                        probabilities = st.session_state.model.predict_proba(text_vector)[0]
                        
                        # CORRECTED: Get sentiment display info using the mapping
                        mapped_sentiment = st.session_state.label_mapping.get(str(prediction), "Neutral")
                        sentiment_name, emoji, card_class, color = get_sentiment_display_info(prediction)
                        
                        # CORRECTED: Create probability mapping
                        prob_dict = {}
                        for i, label in enumerate(st.session_state.unique_labels):
                            display_name = st.session_state.label_mapping[str(label)]
                            prob_dict[display_name] = probabilities[i] * 100
                        
                        # CORRECTED: Ensure the main sentiment matches the highest probability
                        max_prob_index = np.argmax(probabilities)
                        predicted_label = st.session_state.unique_labels[max_prob_index]
                        final_sentiment_name = st.session_state.label_mapping[str(predicted_label)]
                        final_emoji, final_card_class, final_color = get_sentiment_display_info(predicted_label)[1:]
                        
                        # Add to history
                        st.session_state.history.append({
                            'text': user_input[:80] + "..." if len(user_input) > 80 else user_input,
                            'sentiment': final_sentiment_name,
                            'confidence': max(probabilities) * 100,
                            'raw_prediction': prediction
                        })
                        
                        # Display result - CORRECTED
                        st.markdown(f"""
                        <div class="sentiment-card {final_card_class}">
                            <h2 style="margin:0;">{final_emoji} {final_sentiment_name} Sentiment</h2>
                            <p style="margin-top:1rem; font-size:1.1rem;">Confidence: {max(probabilities)*100:.2f}%</p>
                            <p style="margin:0; font-size:0.9rem;">Raw prediction: {prediction}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Show probability distribution
                        st.subheader("📊 Confidence Breakdown")
                        
                        # Create bar chart using matplotlib
                        fig, ax = plt.subplots(figsize=(10, 6))
                        sentiments = list(prob_dict.keys())
                        confidences = list(prob_dict.values())
                        colors = ['#4CAF50' if s == 'Positive' else '#F44336' if s == 'Negative' else '#2196F3' 
                                 for s in sentiments]
                        
                        bars = ax.bar(sentiments, confidences, color=colors)
                        ax.set_ylabel('Confidence (%)')
                        ax.set_title('Sentiment Confidence Scores')
                        ax.set_ylim(0, 100)
                        
                        # Add value labels on bars
                        for bar in bars:
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{height:.1f}%', ha='center', va='bottom')
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
        
        with col2:
            st.subheader("💡 Tweet Examples")
            tweet_examples = [
                "I love the new features in this app! So user-friendly and efficient. Great job team! 👏",
                "This is absolutely terrible. Worst customer service I've ever experienced. Never again!",
                "The weather today is okay, nothing special but not bad either.",
                "Just completed my morning run feeling amazing! #fitness #motivation",
                "Disappointed with the product quality. Expected much better for the price.",
                "Meeting went well today. Productive discussions and good outcomes."
            ]
            
            for i, example in enumerate(tweet_examples):
                if st.button(f"Try: {example[:40]}...", key=f"example_{i}", use_container_width=True):
                    st.session_state.example_text = example
                    st.rerun()
            
            st.markdown("---")
            st.subheader("📝 Tips")
            st.write("""
            - Keep tweets natural and conversational
            - Include emojis and hashtags
            - Mix of short and long tweets
            - Various emotional expressions
            """)

    # TAB 2: BATCH ANALYSIS
    with tab2:
        st.subheader("📊 Analyze Multiple Tweets")
        
        batch_input = st.text_area(
            "Enter multiple tweets (one per line):",
            height=200,
            placeholder="Line 1: First tweet\nLine 2: Second tweet\nLine 3: Third tweet\n\nExample:\nI love this!\nThis is terrible\nIt's okay"
        )
        
        uploaded_file = st.file_uploader("Or upload a CSV file with tweets", type=['csv'])
        
        if st.button("🔍 Analyze All Tweets", type="primary"):
            texts_to_analyze = []
            
            if uploaded_file is not None:
                try:
                    uploaded_df = pd.read_csv(uploaded_file)
                    # Try to find text column
                    text_cols = [col for col in uploaded_df.columns if 'text' in col.lower() or 'tweet' in col.lower() or 'message' in col.lower()]
                    if text_cols:
                        text_col = text_cols[0]
                        texts_to_analyze = uploaded_df[text_col].dropna().astype(str).tolist()
                    else:
                        # Use first column
                        texts_to_analyze = uploaded_df.iloc[:, 0].dropna().astype(str).tolist()
                    st.success(f"📁 Loaded {len(texts_to_analyze)} tweets from file")
                except Exception as e:
                    st.error(f"❌ Error reading file: {str(e)}")
            
            if batch_input.strip():
                batch_texts = [line.strip() for line in batch_input.split('\n') if line.strip()]
                texts_to_analyze.extend(batch_texts)
            
            if texts_to_analyze:
                results = []
                sentiment_counts = {'Positive': 0, 'Negative': 0, 'Neutral': 0}
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, text in enumerate(texts_to_analyze):
                    status_text.text(f"Analyzing tweet {i+1}/{len(texts_to_analyze)}...")
                    
                    text_clean = clean_tweet_text(text)
                    
                    if len(text_clean) >= 3:
                        text_vector = st.session_state.vectorizer.transform([text_clean])
                        prediction = st.session_state.model.predict(text_vector)[0]
                        probabilities = st.session_state.model.predict_proba(text_vector)[0]
                        
                        # CORRECTED: Use the proper mapping
                        sentiment_name = st.session_state.label_mapping.get(str(prediction), "Neutral")
                        emoji = "😊" if sentiment_name == "Positive" else "😡" if sentiment_name == "Negative" else "😐"
                        confidence = max(probabilities) * 100
                        
                        results.append({
                            'Tweet': text[:80] + "..." if len(text) > 80 else text,
                            'Sentiment': sentiment_name,
                            'Emoji': emoji,
                            'Confidence': f"{confidence:.2f}%",
                            'Raw_Label': prediction
                        })
                        
                        sentiment_counts[sentiment_name] += 1
                    
                    progress_bar.progress((i + 1) / len(texts_to_analyze))
                
                status_text.text("✅ Analysis complete!")
                
                if results:
                    results_df = pd.DataFrame(results)
                    
                    # Display results
                    st.subheader("📋 Analysis Results")
                    st.dataframe(results_df, use_container_width=True, height=400)
                    
                    # Download button
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="tweet_sentiment_analysis.csv",
                        mime="text/csv"
                    )
                    
                    # Summary visualization
                    st.subheader("📈 Sentiment Summary")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Pie chart
                        fig_pie = create_pie_chart(
                            list(sentiment_counts.keys()),
                            list(sentiment_counts.values()),
                            "Sentiment Distribution",
                            colors=['#4CAF50', '#F44336', '#2196F3']
                        )
                        st.pyplot(fig_pie)
                        plt.close()
                    
                    with col2:
                        # Bar chart
                        fig_bar = create_bar_chart(
                            list(sentiment_counts.keys()),
                            list(sentiment_counts.values()),
                            "Sentiment Counts",
                            colors=['#4CAF50', '#F44336', '#2196F3']
                        )
                        st.pyplot(fig_bar)
                        plt.close()
                    
                    # Show summary metrics
                    st.subheader("📊 Summary Metrics")
                    total_tweets = len(results)
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Tweets", total_tweets)
                    with col2:
                        st.metric("Positive", sentiment_counts['Positive'])
                    with col3:
                        st.metric("Negative", sentiment_counts['Negative'])
                    with col4:
                        st.metric("Neutral", sentiment_counts['Neutral'])
                
                else:
                    st.warning("No valid tweets to analyze after cleaning.")
            else:
                st.warning("Please enter tweets or upload a file to analyze.")

    # TAB 3: STATISTICS
    with tab3:
        if st.session_state.history:
            st.subheader("📈 Analysis History & Statistics")
            
            history_df = pd.DataFrame(st.session_state.history)
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Analyses", len(history_df))
            with col2:
                avg_confidence = history_df['confidence'].mean()
                st.metric("Avg Confidence", f"{avg_confidence:.2f}%")
            with col3:
                most_common = history_df['sentiment'].mode()[0]
                st.metric("Most Common", most_common)
            with col4:
                positive_pct = (history_df['sentiment'] == 'Positive').mean() * 100
                st.metric("Positive %", f"{positive_pct:.1f}%")
            
            # Sentiment distribution over time
            st.subheader("📊 Sentiment Trend")
            
            # Add sequence numbers for time series
            history_df['sequence'] = range(1, len(history_df) + 1)
            
            fig_trend = create_line_chart(
                history_df['sequence'].tolist(),
                history_df['confidence'].tolist(),
                history_df['sentiment'].tolist(),
                "Confidence Trend Over Analyses"
            )
            st.pyplot(fig_trend)
            plt.close()
            
            # Recent analyses table
            st.subheader("Recent Analyses")
            display_df = history_df.tail(10).iloc[::-1].reset_index(drop=True)
            display_df.index += 1  # Start index from 1
            
            # Apply color coding
            def color_sentiment(val):
                if val == 'Positive':
                    return 'color: #4CAF50'
                elif val == 'Negative':
                    return 'color: #F44336'
                else:
                    return 'color: #2196F3'
            
            styled_df = display_df[['text', 'sentiment', 'confidence']].rename(
                columns={'text': 'Tweet', 'sentiment': 'Sentiment', 'confidence': 'Confidence'}
            ).style.applymap(color_sentiment, subset=['Sentiment'])
            
            st.dataframe(styled_df, use_container_width=True)
            
        else:
            st.info("📝 No analysis history yet. Start analyzing tweets to see statistics!")
            
            # Show some sample statistics from training data
            if st.session_state.dataset_loaded:
                st.subheader("📋 Training Data Overview")
                data = st.session_state.dataset
                sentiment_counts = data['category'].value_counts()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    sentiment_names = [map_sentiment(str(x)) for x in sentiment_counts.index]
                    fig = create_pie_chart(
                        sentiment_names,
                        sentiment_counts.values,
                        "Training Data Distribution",
                        colors=['#4CAF50', '#F44336', '#2196F3']
                    )
                    st.pyplot(fig)
                    plt.close()
                
                with col2:
                    st.write("**Dataset Statistics:**")
                    st.write(f"- Total tweets: {len(data)}")
                    for sentiment, count in sentiment_counts.items():
                        sentiment_name = map_sentiment(sentiment)
                        percentage = (count / len(data)) * 100
                        st.write(f"- {sentiment_name}: {count} ({percentage:.1f}%)")

    # TAB 4: MODEL PERFORMANCE
    with tab4:
        st.subheader("🎯 Model Performance Metrics")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Training Accuracy", f"{st.session_state.train_accuracy*100:.2f}%")
        with col2:
            st.metric("Testing Accuracy", f"{st.session_state.test_accuracy*100:.2f}%")
        
        st.markdown("---")
        
        st.subheader("📊 Model Details")
        st.write("**Algorithm:** Logistic Regression")
        st.write("**Vectorizer:** TF-IDF with n-grams (1,2)")
        st.write("**Max Features:** 5000")
        st.write("**Sentiment Classes:**")
        for label in st.session_state.unique_labels:
            st.write(f"- {label} → {st.session_state.label_mapping[str(label)]}")
        
        st.markdown("---")
        
        st.subheader("🔧 How It Works")
        st.write("""
        1. **Text Cleaning:** Remove URLs, mentions, hashtags, punctuation, numbers
        2. **Feature Extraction:** Convert text to TF-IDF vectors with n-grams
        3. **Classification:** Logistic Regression predicts sentiment
        4. **Confidence Scoring:** Probability distribution across all classes
        
        **Numeric Labels:**
        - `1` = Positive 😊
        - `-1` = Negative 😡  
        - `0` = Neutral 😐
        """)
        
        # Feature importance (top words)
        if st.button("Show Top Predictive Words"):
            try:
                feature_names = st.session_state.vectorizer.get_feature_names_out()
                coefficients = st.session_state.model.coef_
                
                # Create dataframe for each class
                importance_dfs = []
                for i, label in enumerate(st.session_state.unique_labels):
                    sentiment_name = st.session_state.label_mapping[str(label)]
                    feature_imp = pd.DataFrame({
                        'word': feature_names,
                        'importance': coefficients[i],
                        'sentiment': sentiment_name
                    })
                    feature_imp = feature_imp.reindex(feature_imp.importance.abs().sort_values(ascending=False).index)
                    importance_dfs.append(feature_imp.head(10))
                
                top_words_df = pd.concat(importance_dfs)
                
                st.subheader("🔤 Top Predictive Words")
                
                # Create visualization using matplotlib
                fig, axes = plt.subplots(1, 3, figsize=(15, 8))
                sentiments = top_words_df['sentiment'].unique()
                
                for i, sentiment in enumerate(sentiments):
                    sentiment_data = top_words_df[top_words_df['sentiment'] == sentiment].head(10)
                    axes[i].barh(sentiment_data['word'], sentiment_data['importance'])
                    axes[i].set_title(f'{sentiment} Sentiment')
                    axes[i].set_xlabel('Importance')
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                # Also show as table
                st.dataframe(top_words_df, use_container_width=True)
                
            except Exception as e:
                st.error(f"Could not display feature importance: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem 0;">
    <p>🐦 Twitter Sentiment Analysis | Built with ❤️ using Streamlit & Scikit-learn</p>
    <p style="font-size: 0.9rem;">Analyzing emotions in tweets with machine learning</p>
</div>
""", unsafe_allow_html=True)