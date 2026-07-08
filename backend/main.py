import matplotlib
matplotlib.use('Agg')

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import io
import os
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import mlflow
import numpy as np
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from mlflow.tracking import MlflowClient
import matplotlib.dates as mdates
import pickle
import requests
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

model = None
vectorizer = None

def preprocess_comment(comment):
    try:
        comment = comment.lower()
        comment = comment.strip()
        comment = re.sub(r'\n', ' ', comment)
        comment = re.sub(r'[^A-Za-z0-9\s!?.,]', '', comment)

        stop_words = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
        comment = ' '.join([word for word in comment.split() if word not in stop_words])

        lemmatizer = WordNetLemmatizer()
        comment = ' '.join([lemmatizer.lemmatize(word) for word in comment.split()])

        return comment
    except Exception as e:
        print(f"Error in preprocessing comment: {e}")
        return comment

def initialize_app():
    global model, vectorizer
    # Define paths (Docker puts files in /app)
    LOCAL_MODEL_PATH = os.path.join(os.getcwd(), "lgbm_model.pkl") 
    LOCAL_VECT_PATH = os.path.join(os.getcwd(), "tfidf_vectorizer.pkl")
    
    # 1. Try Loading from MLflow (Optional)
    try:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri and "localhost" not in tracking_uri: # Avoid the loop!
            print(f" Connecting to MLflow at: {tracking_uri}")
            mlflow.set_tracking_uri(tracking_uri)
            model_uri = f"models:/yt_chrome_plugin_model/{os.getenv('MODEL_VERSION', '1')}"
            model = mlflow.pyfunc.load_model(model_uri)
            print("Model loaded from MLflow.")
        else:
            print(" Skipping MLflow (URI missing or points to localhost).")
    except Exception as e:
        print(f" MLflow load failed: {e}")

    # 2. Fallback: Load Local Files (The Safety Net)
    if model is None:
        print(f" Attempting to load local model from: {LOCAL_MODEL_PATH}")
        if os.path.exists(LOCAL_MODEL_PATH):
            with open(LOCAL_MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            print(" Local Model loaded successfully.")
        else:
            print(" CRITICAL: No model found locally or in MLflow!")

    # 3. Load Vectorizer (Always local)
    if os.path.exists(LOCAL_VECT_PATH):
        with open(LOCAL_VECT_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        print("✅ Vectorizer loaded.")

# Initialize on startup
initialize_app()

@app.route('/')
def home():
    status = "Online" if model else "Model Error"
    return f"Welcome to TubePulse API. Status: {status}"

@app.route('/fetch_comments', methods=['GET'])
def fetch_comments():
    video_id = request.args.get('videoId')
    if not video_id:
        return jsonify({"error": "No videoId provided"}), 400
    
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        return jsonify({"error": "YOUTUBE_API_KEY is not configured on the backend"}), 500
    
    comments = []
    page_token = ""
    try:
        while len(comments) < 500:
            url = f"https://www.googleapis.com/youtube/v3/commentThreads?part=snippet&videoId={video_id}&maxResults=100&key={api_key}"
            if page_token:
                url += f"&pageToken={page_token}"
            response = requests.get(url)
            data = response.json()
            if response.status_code != 200:
                if comments:
                    break
                return jsonify({"error": data.get("error", {}).get("message", "YouTube API error")}), response.status_code
            
            if 'items' in data:
                for item in data['items']:
                    snippet = item['snippet']['topLevelComment']['snippet']
                    comment_text = snippet['textOriginal']
                    timestamp = snippet['publishedAt']
                    author_id = snippet.get('authorChannelId', {}).get('value', 'Unknown')
                    comments.append({
                        "text": comment_text,
                        "timestamp": timestamp,
                        "authorId": author_id
                    })
            page_token = data.get('nextPageToken')
            if not page_token:
                break
        return jsonify(comments)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ... [Keep your existing /predict, /generate_chart, etc. routes exactly as they were] ...
# (I am omitting them here to save space, but DO NOT DELETE THEM from your file)
@app.route('/predict_with_timestamps', methods=['POST'])
def predict_with_timestamps():
    data = request.json
    comments_data = data.get('comments')
    if not comments_data: return jsonify({"error": "No comments"}), 400
    try:
        comments = [item['text'] for item in comments_data]
        timestamps = [item['timestamp'] for item in comments_data]
        preprocessed = [preprocess_comment(c) for c in comments]
        dense = vectorizer.transform(preprocessed).toarray()
        preds = [str(p) for p in model.predict(dense).tolist()]
        return jsonify([{"comment": c, "sentiment": s, "timestamp": t} for c, s, t in zip(comments, preds, timestamps)])
    except Exception as e: return jsonify({"error": str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    comments = data.get('comments')
    
    if not comments:
        return jsonify({"error": "No comments provided"}), 400

    try:
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]
        
        transformed_comments = vectorizer.transform(preprocessed_comments)

        dense_comments = transformed_comments.toarray()
        
        predictions = model.predict(dense_comments).tolist()
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500
    
    response = [{"comment": comment, "sentiment": sentiment} for comment, sentiment in zip(comments, predictions)]
    return jsonify(response)

@app.route('/generate_chart', methods=['POST'])
def generate_chart():
    try:
        data = request.get_json()
        sentiment_counts = data.get('sentiment_counts')
        
        if not sentiment_counts:
            return jsonify({"error": "No sentiment counts provided"}), 400

        labels = ['Positive', 'Neutral', 'Negative']
        sizes = [
            int(sentiment_counts.get('1', 0)),
            int(sentiment_counts.get('0', 0)),
            int(sentiment_counts.get('-1', 0))
        ]
        if sum(sizes) == 0:
            raise ValueError("Sentiment counts sum to zero")
        
        colors = ['#36A2EB', '#C9CBCF', '#FF6384'] 

        plt.figure(figsize=(6, 6))
        plt.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=140,
            textprops={'color': 'w'}
        )
        plt.axis('equal')

        img_io = io.BytesIO()
        plt.savefig(img_io, format='PNG', transparent=True)
        img_io.seek(0)
        plt.close()

        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_chart: {e}")
        return jsonify({"error": f"Chart generation failed: {str(e)}"}), 500

@app.route('/generate_wordcloud', methods=['POST'])
def generate_wordcloud():
    try:
        data = request.get_json()
        comments = data.get('comments')

        if not comments:
            return jsonify({"error": "No comments provided"}), 400

        preprocessed_comments = [preprocess_comment(comment) for comment in comments]
        text = ' '.join(preprocessed_comments)

        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='black',
            colormap='Blues',
            stopwords=set(stopwords.words('english')),
            collocations=False
        ).generate(text)

        img_io = io.BytesIO()
        wordcloud.to_image().save(img_io, format='PNG')
        img_io.seek(0)

        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_wordcloud: {e}")
        return jsonify({"error": f"Word cloud generation failed: {str(e)}"}), 500

@app.route('/generate_trend_graph', methods=['POST'])
def generate_trend_graph():
    try:
        data = request.get_json()
        sentiment_data = data.get('sentiment_data')

        if not sentiment_data:
            return jsonify({"error": "No sentiment data provided"}), 400

        df = pd.DataFrame(sentiment_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        df['sentiment'] = df['sentiment'].astype(int)

        sentiment_labels = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}

        monthly_counts = df.resample('M')['sentiment'].value_counts().unstack(fill_value=0)
        monthly_totals = monthly_counts.sum(axis=1)
        monthly_percentages = (monthly_counts.T / monthly_totals).T * 100

        for sentiment_value in [-1, 0, 1]:
            if sentiment_value not in monthly_percentages.columns:
                monthly_percentages[sentiment_value] = 0

        monthly_percentages = monthly_percentages[[-1, 0, 1]]

        plt.figure(figsize=(12, 6))

        colors = {-1: 'red', 0: 'gray', 1: 'green'}

        for sentiment_value in [-1, 0, 1]:
            plt.plot(
                monthly_percentages.index,
                monthly_percentages[sentiment_value],
                marker='o',
                linestyle='-',
                label=sentiment_labels[sentiment_value],
                color=colors[sentiment_value]
            )

        plt.title('Monthly Sentiment Percentage Over Time')
        plt.xlabel('Month')
        plt.ylabel('Percentage of Comments (%)')
        plt.grid(True)
        plt.xticks(rotation=45)

        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=12))

        plt.legend()
        plt.tight_layout()

        img_io = io.BytesIO()
        plt.savefig(img_io, format='PNG')
        img_io.seek(0)
        plt.close()

        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"Error in /generate_trend_graph: {e}")
        return jsonify({"error": f"Trend graph generation failed: {str(e)}"}), 500

if __name__ == '__main__':
    debug_mode = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    app.run(host='0.0.0.0', port=5000, debug=debug_mode)