import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity
from sklearn.model_selection import train_test_split
import warnings
import gdown
import os

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="📚 Book Recommendation System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stApp {
        max-width: 1400px;
        margin: 0 auto;
    }
    h1 {
        color: #2c3e50;
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 700;
    }
    h2, h3 {
        color: #34495e;
        font-family: 'Helvetica Neue', sans-serif;
    }
    .book-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
        transition: transform 0.3s ease;
    }
    .book-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 5px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    </style>
""", unsafe_allow_html=True)

# Cache data loading and preprocessing
@st.cache_data(show_spinner=False)
def download_and_load_data():
    """Download and load all three datasets"""
    file_configs = [
        ('1E5C0IxG0VmELDpeC3ff6pnw3dubt9JJ9', 'downloaded_data_from_drive'),
        ('1K2QUep-QR5GmSrq_nrLIsgdCYWNwN7-4', 'another_downloaded_data_from_drive'),
        ('1xLjfWiMA7f8_gEtGc0Ebb4HvWkZ32dX6', 'third_downloaded_data_from_drive')
    ]
    
    for file_id, output_filename in file_configs:
        if not os.path.exists(output_filename):
            gdown.download(id=file_id, output=output_filename, quiet=False)
    
    # Load datasets
    df1 = pd.read_csv('downloaded_data_from_drive', encoding='latin1', sep=';')
    df2 = pd.read_csv('another_downloaded_data_from_drive', encoding='latin1', sep=',', 
                      engine='python', on_bad_lines='skip')
    df3 = pd.read_csv('third_downloaded_data_from_drive', encoding='latin1', sep=';', 
                      engine='python', on_bad_lines='skip')
    
    return df1, df2, df3

@st.cache_data(show_spinner=False)
def preprocess_data(df1, df2, df3):
    """Merge and preprocess the datasets"""
    # Merge datasets
    merged_1 = pd.merge(df1, df2, on='ISBN', how='inner')
    df_final = pd.merge(merged_1, df3, on='User-ID', how='inner')
    
    # Drop unnecessary columns
    columns_to_drop = [col for col in df_final.columns if 'Unnamed:' in str(col)]
    columns_to_drop.extend(['Image-URL-S', 'Image-URL-M', 'Image-URL-L'])
    df_final = df_final.drop(columns=columns_to_drop, errors='ignore')
    
    # Fill missing values
    df_final['Book-Author'] = df_final['Book-Author'].fillna('Unknown')
    df_final['Publisher'] = df_final['Publisher'].fillna('Unknown')
    
    # Handle Year-Of-Publication
    current_year = pd.Timestamp.now().year
    df_final['Year-Of-Publication'] = pd.to_numeric(df_final['Year-Of-Publication'], errors='coerce')
    df_final.loc[(df_final['Year-Of-Publication'] > current_year) | 
                 (df_final['Year-Of-Publication'] < 1000), 'Year-Of-Publication'] = np.nan
    median_year = df_final['Year-Of-Publication'].median()
    df_final['Year-Of-Publication'] = df_final['Year-Of-Publication'].fillna(median_year)
    
    # Handle Age
    median_age = df_final['Age'].median()
    df_final.loc[(df_final['Age'] < 5) | (df_final['Age'] > 100), 'Age'] = np.nan
    df_final['Age'] = df_final['Age'].fillna(median_age)
    
    # Remove duplicates
    df_final.drop_duplicates(inplace=True)
    
    # Sample data
    df_sampled = df_final.sample(n=min(10001, len(df_final)), random_state=65085095, replace=False)
    
    return df_sampled

@st.cache_data(show_spinner=False)
def split_and_prepare_data(df_sampled):
    """Split data into train/test and prepare matrices"""
    # Train-test split
    train_df, test_df = train_test_split(df_sampled, test_size=0.2, random_state=65085095)
    
    # Create user-item matrix
    user_item_matrix = train_df.pivot_table(
        index='User-ID', 
        columns='ISBN', 
        values='Book-Rating'
    ).fillna(0)
    
    # Book features
    book_features = train_df[['ISBN', 'Book-Title', 'Book-Author', 'Publisher']].drop_duplicates(subset=['ISBN'])
    
    return train_df, test_df, user_item_matrix, book_features

@st.cache_resource(show_spinner=False)
def build_recommendation_models(_user_item_matrix, _book_features):
    """Build all recommendation models"""
    # Content-based: TF-IDF
    book_features_copy = _book_features.copy()
    book_features_copy['text_features'] = (
        book_features_copy['Book-Title'].astype(str) + ' ' +
        book_features_copy['Book-Author'].astype(str) + ' ' +
        book_features_copy['Publisher'].astype(str)
    )
    
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', min_df=5, max_df=0.85)
    tfidf_matrix = tfidf_vectorizer.fit_transform(book_features_copy['text_features'])
    cosine_sim_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)
    
    # Collaborative filtering: User similarity
    user_similarity_matrix = cosine_similarity(_user_item_matrix)
    
    # KNN-based
    item_user_matrix = _user_item_matrix.T
    knn_model = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=20, n_jobs=-1)
    knn_model.fit(item_user_matrix)
    
    # SVD for matrix factorization
    svd_model = TruncatedSVD(n_components=50, random_state=65085095)
    user_latent_features = svd_model.fit_transform(_user_item_matrix)
    
    return {
        'cosine_sim_matrix': cosine_sim_matrix,
        'user_similarity_matrix': user_similarity_matrix,
        'knn_model': knn_model,
        'item_user_matrix': item_user_matrix,
        'book_features': book_features_copy,
        'user_item_matrix': _user_item_matrix
    }

def get_content_based_recommendations(book_title, models, N=5):
    """Get content-based recommendations"""
    book_features = models['book_features']
    cosine_sim_matrix = models['cosine_sim_matrix']
    
    book_indices = book_features[book_features['Book-Title'] == book_title].index.tolist()
    
    if not book_indices:
        return pd.DataFrame()
    
    idx = book_indices[0]
    sim_scores = list(enumerate(cosine_sim_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:N+1]
    book_indices = [i[0] for i in sim_scores]
    
    return book_features.iloc[book_indices][['Book-Title', 'Book-Author', 'Publisher']]

def get_collaborative_filtering_recommendations(user_id, models, N=5):
    """Get collaborative filtering recommendations"""
    user_item_matrix = models['user_item_matrix']
    user_similarity_matrix = models['user_similarity_matrix']
    book_features = models['book_features']
    
    try:
        user_idx = user_item_matrix.index.get_loc(user_id)
    except KeyError:
        return pd.DataFrame()
    
    user_sim_scores = list(enumerate(user_similarity_matrix[user_idx]))
    user_sim_scores = sorted(user_sim_scores, key=lambda x: x[1], reverse=True)[1:]
    top_similar_users_indices = [i[0] for i in user_sim_scores]
    
    target_user_rated_books = user_item_matrix.loc[user_id][user_item_matrix.loc[user_id] > 0].index.tolist()
    recommendation_scores = {}
    
    for sim_user_idx in top_similar_users_indices:
        sim_user_id = user_item_matrix.index[sim_user_idx]
        sim_user_books = user_item_matrix.loc[sim_user_id][user_item_matrix.loc[sim_user_id] > 0]
        
        for book_isbn, rating in sim_user_books.items():
            if book_isbn not in target_user_rated_books and rating >= 7:
                if book_isbn not in recommendation_scores:
                    recommendation_scores[book_isbn] = 0
                recommendation_scores[book_isbn] += rating * user_sim_scores[top_similar_users_indices.index(sim_user_idx)][1]
    
    sorted_recommendations = sorted(recommendation_scores.items(), key=lambda item: item[1], reverse=True)
    top_n_recommendations_isbn = [book_isbn for book_isbn, score in sorted_recommendations[:N]]
    
    recommended_books = book_features[book_features['ISBN'].isin(top_n_recommendations_isbn)]
    return recommended_books[['Book-Title', 'Book-Author', 'Publisher']]

def get_knn_recommendations(book_title, models, N=5):
    """Get KNN-based recommendations"""
    book_features = models['book_features']
    knn_model = models['knn_model']
    item_user_matrix = models['item_user_matrix']
    
    book_isbn_series = book_features[book_features['Book-Title'] == book_title]['ISBN']
    if book_isbn_series.empty:
        return pd.DataFrame()
    
    book_isbn = book_isbn_series.iloc[0]
    
    try:
        book_idx = item_user_matrix.index.get_loc(book_isbn)
    except KeyError:
        return pd.DataFrame()
    
    distances, indices = knn_model.kneighbors(
        item_user_matrix.iloc[book_idx].values.reshape(1, -1), 
        n_neighbors=N+1
    )
    
    similar_book_indices = indices.flatten()[1:]
    similar_book_distances = distances.flatten()[1:]
    recommended_isbns = item_user_matrix.index[similar_book_indices].tolist()
    
    recommended_books_df = book_features[book_features['ISBN'].isin(recommended_isbns)]
    distance_map = {item_user_matrix.index[idx]: dist for idx, dist in zip(similar_book_indices, similar_book_distances)}
    recommended_books_df['Similarity_Score'] = recommended_books_df['ISBN'].map(distance_map).apply(lambda x: 1 - x)
    recommended_books_df = recommended_books_df.sort_values(by='Similarity_Score', ascending=False).drop_duplicates(subset=['ISBN'])
    
    return recommended_books_df[['Book-Title', 'Book-Author', 'Publisher', 'Similarity_Score']].head(N)

def display_book_card(book_row, index, show_similarity=False):
    """Display a single book card with beautiful formatting"""
    with st.container():
        st.markdown(f"""
        <div class="book-card">
            <h3 style="color: #667eea; margin-bottom: 10px;">📖 {book_row['Book-Title']}</h3>
            <p style="margin: 5px 0;"><strong>✍️ Author:</strong> {book_row['Book-Author']}</p>
            <p style="margin: 5px 0;"><strong>🏢 Publisher:</strong> {book_row['Publisher']}</p>
            {f'<p style="margin: 5px 0;"><strong>🎯 Similarity Score:</strong> {book_row["Similarity_Score"]:.4f}</p>' if show_similarity and 'Similarity_Score' in book_row else ''}
        </div>
        """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown("<h1 style='text-align: center; color: #667eea;'>📚 Intelligent Book Recommendation System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 18px; color: #7f8c8d;'>Discover your next favorite book using advanced AI algorithms</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Initialize session state
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/book.png", width=80)
        st.markdown("## 🎛️ Control Panel")
        st.markdown("---")
        
        if not st.session_state.data_loaded:
            if st.button("🚀 Load Data & Build Models", use_container_width=True):
                with st.spinner("⏳ Loading and processing data... This may take a few minutes."):
                    try:
                        # Load data
                        df1, df2, df3 = download_and_load_data()
                        df_sampled = preprocess_data(df1, df2, df3)
                        train_df, test_df, user_item_matrix, book_features = split_and_prepare_data(df_sampled)
                        models = build_recommendation_models(user_item_matrix, book_features)
                        
                        # Store in session state
                        st.session_state.train_df = train_df
                        st.session_state.test_df = test_df
                        st.session_state.models = models
                        st.session_state.data_loaded = True
                        
                        st.success("✅ Data loaded and models built successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Error loading data: {str(e)}")
        
        if st.session_state.data_loaded:
            st.success("✅ Models Ready")
            
            st.markdown("### 📊 Dataset Statistics")
            st.metric("Training Samples", len(st.session_state.train_df))
            st.metric("Test Samples", len(st.session_state.test_df))
            st.metric("Unique Books", st.session_state.models['book_features'].shape[0])
            st.metric("Unique Users", len(st.session_state.models['user_item_matrix'].index))
    
    # Main content
    if not st.session_state.data_loaded:
        st.info("👈 Please click 'Load Data & Build Models' in the sidebar to begin")
        
        # Display some info about the system
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h2>🎯</h2>
                <h3>Content-Based</h3>
                <p>Recommends books similar to ones you like</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h2>👥</h2>
                <h3>Collaborative Filtering</h3>
                <p>Finds books loved by similar users</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h2>🤖</h2>
                <h3>KNN Algorithm</h3>
                <p>Uses nearest neighbors to find matches</p>
            </div>
            """, unsafe_allow_html=True)
    
    else:
        # Create tabs for different recommendation types
        tab1, tab2, tab3 = st.tabs(["👤 User-Based Recommendations", "📈 Analytics", "ℹ️ About"])
        
        with tab1:
            st.markdown("### 🎯 Get Personalized Recommendations for a User")
            st.markdown("Select a user ID from the test dataset to see personalized book recommendations")
            
            # Get test user IDs
            test_user_ids = sorted(st.session_state.test_df['User-ID'].unique())
            
            col1, col2 = st.columns([2, 1])
            with col1:
                selected_user_id = st.selectbox(
                    "Select User ID",
                    options=test_user_ids,
                    help="Choose a user from the test dataset"
                )
            
            with col2:
                num_recommendations = st.slider(
                    "Number of Recommendations",
                    min_value=3,
                    max_value=10,
                    value=5
                )
            
            if st.button("🔮 Get Recommendations", key="user_recs", use_container_width=True):
                with st.spinner("🔍 Finding perfect books for you..."):
                    # Get user's reading history
                    user_books = st.session_state.train_df[
                        st.session_state.train_df['User-ID'] == selected_user_id
                    ][['Book-Title', 'Book-Author', 'Book-Rating']].sort_values(
                        by='Book-Rating', ascending=False
                    ).head(5)
                    
                    if not user_books.empty:
                        st.markdown("#### 📚 User's Reading History (Top Rated Books)")
                        for idx, row in user_books.iterrows():
                            st.markdown(f"⭐ **{row['Book-Rating']}/10** - {row['Book-Title']} by {row['Book-Author']}")
                        st.markdown("---")
                    
                    # Get collaborative filtering recommendations
                    st.markdown("#### 👥 Collaborative Filtering Recommendations")
                    st.markdown("*Based on users with similar reading patterns*")
                    cf_recs = get_collaborative_filtering_recommendations(
                        selected_user_id, 
                        st.session_state.models, 
                        N=num_recommendations
                    )
                    
                    if not cf_recs.empty:
                        for idx, row in cf_recs.iterrows():
                            display_book_card(row, idx)
                    else:
                        st.warning("⚠️ No collaborative filtering recommendations available for this user.")
        
        with tab2:
            st.markdown("### 📊 Dataset Analytics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📈 Rating Distribution")
                fig, ax = plt.subplots(figsize=(10, 6))
                rating_counts = st.session_state.train_df['Book-Rating'].value_counts().sort_index()
                bars = ax.bar(rating_counts.index, rating_counts.values, color='#667eea', alpha=0.8)
                ax.set_xlabel('Book Rating', fontsize=12, fontweight='bold')
                ax.set_ylabel('Number of Ratings', fontsize=12, fontweight='bold')
                ax.set_title('Distribution of Book Ratings', fontsize=14, fontweight='bold')
                ax.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
            
            with col2:
                st.markdown("#### 👥 User Age Distribution")
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.hist(st.session_state.train_df['Age'].dropna(), bins=30, color='#764ba2', alpha=0.8, edgecolor='black')
                ax.set_xlabel('Age', fontsize=12, fontweight='bold')
                ax.set_ylabel('Number of Users', fontsize=12, fontweight='bold')
                ax.set_title('Distribution of User Ages', fontsize=14, fontweight='bold')
                ax.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
            
            st.markdown("#### 📚 Top 10 Most Reviewed Books")
            # Get top 10 most reviewed books
            isbn_counts = st.session_state.train_df['ISBN'].value_counts().head(10)
            
            # Create a proper DataFrame from the Series
            top_books_data = pd.DataFrame({
                'ISBN': isbn_counts.index,
                'Review_Count': isbn_counts.values
            })
            
            # Get book details
            top_books_df = st.session_state.train_df[
                st.session_state.train_df['ISBN'].isin(top_books_data['ISBN'])
            ][['ISBN', 'Book-Title', 'Book-Author']].drop_duplicates()
            
            # Merge to get complete information
            top_books_with_titles = pd.merge(
                top_books_data,
                top_books_df,
                on='ISBN'
            )[['Book-Title', 'Book-Author', 'Review_Count']]
            top_books_with_titles.columns = ['Book Title', 'Author', 'Number of Reviews']
            
            # Sort by number of reviews
            top_books_with_titles = top_books_with_titles.sort_values('Number of Reviews', ascending=False)
            
            fig, ax = plt.subplots(figsize=(12, 8))
            bars = ax.barh(range(len(top_books_with_titles)), top_books_with_titles['Number of Reviews'], color='#667eea')
            ax.set_yticks(range(len(top_books_with_titles)))
            ax.set_yticklabels([f"{row['Book Title'][:40]}..." if len(row['Book Title']) > 40 else row['Book Title'] 
                                for _, row in top_books_with_titles.iterrows()], fontsize=10)
            ax.set_xlabel('Number of Reviews', fontsize=12, fontweight='bold')
            ax.set_title('Top 10 Most Frequently Reviewed Books', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        
        with tab3:
            st.markdown("### ℹ️ About This Recommendation System")
            
            st.markdown("""
            This intelligent book recommendation system uses multiple advanced algorithms to provide personalized book suggestions:
            
            #### 🎯 Recommendation Algorithms
            
            **1. Content-Based Filtering**
            - Uses TF-IDF vectorization on book titles, authors, and publishers
            - Calculates cosine similarity between books
            - Recommends books with similar textual features
            
            **2. Collaborative Filtering**
            - Analyzes user-user similarity based on rating patterns
            - Finds users with similar reading preferences
            - Recommends books that similar users have rated highly
            
            **3. K-Nearest Neighbors (KNN)**
            - Uses cosine distance metric in the item-user matrix
            - Finds the nearest neighboring books
            - Provides similarity scores for recommendations
            
            #### 📊 Dataset Information
            - The system is trained on real book rating data
            - Data is split into 80% training and 20% testing
            - Multiple preprocessing steps ensure data quality
            
            #### 🚀 Features
            - Interactive user selection from test dataset
            - Multiple recommendation algorithms for comparison
            - Beautiful, responsive UI with data visualizations
            - Real-time recommendation generation
            
            #### 👨‍💻 Technical Stack
            - **Frontend**: Streamlit
            - **ML Libraries**: scikit-learn, pandas, numpy
            - **Algorithms**: TF-IDF, SVD, KNN, Cosine Similarity
            
            ---
            
            *Built with ❤️ using Python and Streamlit*
            """)

if __name__ == "__main__":
    main()