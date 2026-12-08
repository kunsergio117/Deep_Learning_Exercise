# Applied Machine Learning, NLP & Deep Learning Case Studies

A curated collection of **Natural Language Processing (NLP)**, **Sentiment Analysis**, **Deep Learning**, and **Applied Machine Learning** implementations built in Python, Jupyter Notebooks, TensorFlow/Keras, and Scikit-learn.

---

## Repository Modules & How They Were Built

### 1. Natural Language Processing (`NLP/`)
Foundational and applied text-processing pipelines covering:
- **Text Normalization & Pattern Extraction:** String manipulation and Regular Expressions (`01 Working with String.ipynb`, `02 Regular Expressions Completed.ipynb`).
- **Linguistic Analysis:** Sentence segmentation, tokenization, stemming, lemmatization, WordNet lexical lookups, Part-of-Speech (POS) tagging, chunking, and Named Entity Recognition (NER) (`03 Sentence Segmentation...ipynb`, `04 Stemming, WordNet, POS Tagging...ipynb`).
- **Applied Project:** End-to-end tweet text preprocessing pipeline on Singapore social media data (`NLP/Assessment/Project - Text Pre-processing for Tweets.ipynb` + `singapore.csv`).

### 2. Sentiment Analysis & Web Scraping (`Sentiment_analysis/`)
- **Lexicon-Based Modeling:** Polarity scoring using the Hu & Liu English Opinion Lexicon (`01 Lexicon Based Sentiment Analysis Complete.ipynb`, `opinion-lexicon-English/`).
- **Supervised Classification & Feature Engineering:** Vectorization and classification pipelines for movie reviews (`03 Getting Started With Classification...ipynb`, `04 Better Sentiment Analysis for Movie Reviews.ipynb`).
- **End-to-End Scraping + Sentiment Pipeline:** Automated Amazon product review scraping (`06 Web Scrapping of Amazon Product Reviews Complete.ipynb`) paired with an applied sentiment analyzer (`Project - Amazon Product Review Sentiment Analyzer.ipynb`).

### 3. Deep Learning & Applied ML (`Movie_Reviews_Practice.ipynb`, `Deep_Learning_pythform.py`, `Applied_ML/`)
- **TensorFlow / Keras NLP Binary Classification:** Neural network trained on the **IMDB 50,000 Movie Reviews** dataset (25k train / 25k test) to classify positive vs. negative sentiment from tokenized review sequences, including hyperparameter tuning exercises.
- **Core ML Algorithms (`Applied_ML/Practical/`):** Hands-on notebooks implementing **K-Means Clustering**, **K-Nearest Neighbors (KNN)**, **Linear/Logistic Regression**, **Support Vector Machines (SVM)**, **Artificial Neural Networks (ANN)**, and **Deep Learning (DL)** across tabular datasets (`Automobile_data.csv`, `Mall_Customers.csv`, `bank.csv`, `diabetes.csv`, `resale-sample.csv`).

---

## Frameworks & Tech Stack

- **Deep Learning:** TensorFlow, Keras
- **NLP & Text Processing:** NLTK, Python `re`, Opinion Lexicon
- **Classical ML & Data:** Scikit-learn, Pandas, NumPy, Matplotlib / Seaborn
- **Environment:** Python 3.11+, Jupyter Notebook

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/kunsergio117/Deep_Learning_Exercise.git
cd Deep_Learning_Exercise

# Install core libraries
pip install tensorflow scikit-learn nltk pandas numpy matplotlib jupyter

# Launch Jupyter to explore notebooks
jupyter notebook
```