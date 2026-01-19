# 📰 Advanced Fake News Detection System (Machine Learning)

## 📌 Project Overview

The **Advanced Fake News Detection System** is a machine learning–based application designed to analyze and classify news content as **REAL** or **FAKE**. It combines **text preprocessing**, **TF-IDF feature extraction**, **logistic regression**, and **advanced linguistic & heuristic analysis** to improve prediction accuracy. The system also supports **real-time news verification from URLs** by scraping online articles and evaluating source credibility.

---

## 🎯 Key Objectives

* Detect fake news using machine learning and natural language processing techniques
* Analyze linguistic patterns and sensational cues commonly found in fake news
* Evaluate source credibility for enhanced decision-making
* Provide confidence scores and detailed prediction breakdowns

---

## ⚙️ Features

* **Text Cleaning & Preprocessing** (URLs, HTML tags, punctuation removal)
* **TF-IDF Vectorization** with n-grams (1–3)
* **Logistic Regression Model** for classification
* **Linguistic Feature Extraction** (sentiment, subjectivity, polarity, word statistics)
* **Headline Pattern Analysis** (capitalization, emotional words, exclamations)
* **Source Credibility Scoring**
* **Ensemble-Based Prediction** using weighted scores
* **Model Saving & Loading** using Joblib
* **Real-Time News Verification** via web scraping

---

## 🛠️ Technologies Used

* **Programming Language:** Python
* **Libraries & Frameworks:**

  * Pandas, NumPy
  * Scikit-learn
  * TextBlob
  * BeautifulSoup
  * Requests
  * Joblib
* **Machine Learning Techniques:**

  * TF-IDF Vectorization
  * Logistic Regression
* **Concepts:**

  * Natural Language Processing (NLP)
  * Data Preprocessing
  * Feature Engineering
  * Model Evaluation

---

## 🧠 System Architecture

1. Input news text or URL
2. Text cleaning and preprocessing
3. Feature extraction (TF-IDF + linguistic + headline patterns)
4. Machine learning prediction
5. Source credibility evaluation
6. Ensemble scoring and final verdict

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install pandas numpy scikit-learn textblob beautifulsoup4 requests joblib
```

### 2️⃣ Run the Application

```bash
python fake_news_detecctor.py


## 🧪 Model Training

The model is trained using sample labeled data:

* `1` → Fake News
* `0` → Real News

Training includes:

* Text vectorization using TF-IDF
* Logistic regression model fitting

---

## 🔍 Sample Output

* **Verdict:** REAL / FAKE
* **Confidence Score:** Percentage likelihood
* **Detailed Breakdown:**

  * ML score
  * Linguistic score
  * Headline score
  * Source credibility score

---

## 📂 Model Persistence

* Save trained model:

```python
detector.save_model()
```

* Load trained model:

```python
detector.load_model()


## 📈 Future Enhancements

* Integration with deep learning models (LSTM / Transformers)
* Larger real-world datasets for improved accuracy
* Web-based UI using Flask or Gradio
* Multilingual fake news detection


## 👨‍💻 Author

**Mandadi Ganesh**
B.Tech – Computer Science Engineering
Aspiring Software Engineer | Machine Learning Enthusiast

---

## 📄 License

This project is developed for **academic and learning purposes**.



⭐ *If you find this project useful, feel free to star the repository!*
