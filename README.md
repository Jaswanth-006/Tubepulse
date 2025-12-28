# Tubepulse-chrome-extension


# End-to-End MLOps Pipeline for Real-Time YouTube Sentiment Analysis

An automated, real-time Machine Learning Operations (MLOps) pipeline designed to extract, analyze, and visualize sentiment from YouTube comments. This system bridges the gap between raw unstructured text and actionable insights by providing a browser-based dashboard for content creators and brands.

## 📖 Table of Contents

* [Introduction](https://www.google.com/search?q=%23-introduction)
* [Key Features](https://www.google.com/search?q=%23-key-features)
* [System Architecture](https://www.google.com/search?q=%23-system-architecture)
* [Tech Stack](https://www.google.com/search?q=%23-tech-stack)
* [Dataset & Modeling](https://www.google.com/search?q=%23-dataset--modeling)
* [Installation & Setup](https://www.google.com/search?q=%23-installation--setup)
* [Project Timeline](https://www.google.com/search?q=%23-project-timeline)
* [Team](https://www.google.com/search?q=%23-team)

## 💡 Introduction

YouTube comments are a primary source of feedback, but the sheer volume makes manual analysis impossible. This project solves that problem by building a "smart" system that reads comments for you. We utilize a real-time pipeline to instantly classify viewer opinions as **Positive**, **Negative**, or **Neutral**.

### Problem Statement

* **Volume:** Popular videos receive thousands of comments, making manual reading unscalable.
* **Noise:** Valuable feedback is often buried under spam and irrelevant text.
* **Latency:** Traditional tools are disconnected from the user's browsing experience.

## 🚀 Key Features

* **Chrome Extension Interface:** A user-friendly browser plugin that fetches live comments and displays a sentiment dashboard (Pie Charts, Word Clouds) directly on the YouTube page.
* **Real-Time Inference:** Instant classification using a lightweight LightGBM model.
* **Automated MLOps Pipeline:** fully automated workflow where code changes trigger testing and deployment via GitHub Actions.
* **Reproducibility:** Data versioning with DVC and experiment tracking with MLflow.

## 🏗 System Architecture

The system is divided into three main zones: **Training**, **Deployment**, and **Inference**.

1. **Zone 1: Training Pipeline (AWS EC2/Local)**
* Ingests data from the Reddit Dataset (Proxy for YouTube comments).
* Tracks data versions using **DVC**.
* Trains a **LightGBM** model with SMOTE for class balancing.
* Logs metrics and registers the best model using **MLflow** on AWS.


2. **Zone 2: Deployment (CI/CD)**
* **GitHub Actions** triggers on code push.
* Builds a **Docker** image of the Flask application.
* Pushes the image to **AWS ECR** and deploys it to an **AWS EC2** instance.


3. **Zone 3: Inference (User)**
* **Chrome Extension** sends comments from the active YouTube tab to the backend.
* **Flask API** loads the trained model from S3 and returns sentiment scores.
* **Dashboard** visualizes the results for the user.



## 🛠 Tech Stack

* **Programming:** Python (3.8+), JavaScript (Chrome Extension).
* **Machine Learning:** LightGBM, Scikit-Learn, SMOTE, NLTK.
* **MLOps Tools:**
* **DVC:** Data Version Control.
* **MLflow:** Experiment tracking and model registry.


* **Cloud & DevOps:**
* **AWS:** EC2 (Compute), S3 (Storage), ECR (Container Registry).
* **Docker:** Containerization.
* **GitHub Actions:** CI/CD Automation.


* **APIs:** YouTube Data API v3, Flask Framework.

## 📊 Dataset & Modeling

To avoid API rate limits during training, we utilize a proxy dataset that mirrors the informal nature of social media text.

* **Dataset:** Reddit Comment Sentiment Dataset (e.g., Sentiment140).
* **Preprocessing:** Cleaning (URL/stopword removal), Tokenization, and TF-IDF Vectorization.
* **Handling Imbalance:** **SMOTE** (Synthetic Minority Over-sampling Technique) is applied to ensure balanced training classes.
* **Model:** **LightGBM** Classifier, targeted to achieve >85% accuracy.

## 🗓 Project Timeline

| Phase | Weeks | Dates | Key Activities |
| --- | --- | --- | --- |
| **Phase 1** | Week 1 | Dec 22 - Dec 28 | Project Setup, Repo creation, `template.py`, EDA. |
| **Phase 2** | Week 2 | Dec 29 - Jan 04 | Data Ingestion, Cleaning, DVC Initialization. |
| **Phase 3** | Week 3 | Jan 05 - Jan 11 | Model Training (Local) with LightGBM. |
| **Phase 4** | Week 4 | Jan 12 - Jan 18 | Cloud Tracking setup (AWS EC2 & MLflow). |
| **Phase 5** | Week 5 | Jan 19 - Jan 25 | Backend Dev (Flask API & `/predict` endpoint). |
| **Phase 6** | Week 6 | Jan 26 - Feb 01 | Frontend Dev (Chrome Extension Manifest V3). |
| **Phase 7** | Week 7 | Feb 02 - Feb 08 | Integration (Chrome Ext -> API -> Backend). |
| **Phase 8/9** | Week 8-9 | Feb 09 - Feb 22 | Deployment (Docker, AWS ECR, CI/CD), Testing & Optimization. |
| **Final** | Week 10 | Feb 23 - Feb 28 | Final Submission & Demo. |


## 🔗 References

1. [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
2. [DVC Documentation](https://dvc.org/doc)
3. Ke, G., et al. "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." NIPS, 2017.
4. [YouTube Data API v3](https://developers.google.com/youtube/v3)

5. Grinberg, M. "Flask Web Development." O'Reilly Media, 2018.

