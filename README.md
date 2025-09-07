# SmartMail - Spam Detection Web App

## Overview

SmartMail is a web application for detecting spam emails using machine learning and natural language processing. Built with Python, Scikit-learn, and Streamlit, it provides real-time spam classification for both text and image-based email content.

---

## Features

- **Real-time Spam Detection:** Instantly classifies emails as spam or not spam.
- **Confidence Scoring:** Displays the model's confidence for each prediction.
- **Email-style UI:** User-friendly interface with drag-and-drop support for email files and images.
- **OCR Integration:** Extracts text from images using PyTesseract for spam analysis.
- **Custom NLP Pipeline:** Advanced preprocessing and TF-IDF vectorization for improved accuracy.

---

## Tech Stack

- **Python**
- **Scikit-learn**
- **Streamlit**
- **NLP (Natural Language Processing)**
- **TfidfVectorizer**
- **PyTesseract (OCR)**

---

## Dataset

- **SpamAssassin Dataset:** Used for training and evaluating the Naive Bayes spam detection model.

---

## Usage

1. **Start the Streamlit app:**
    ```bash
    streamlit run app.py
    ```

2. **Upload an email (text or image) via the UI.**
3. **View the classification result and confidence score.**
