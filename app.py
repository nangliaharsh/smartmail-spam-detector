import streamlit as st
from PIL import Image
import pytesseract
import pickle
from utils.text_cleaner import clean_text

# Load model and vectorizer
model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

st.set_page_config(page_title="SmartMail Spam Detector", layout="centered")
st.title("📨 SmartMail: Spam Detection App")
st.caption("Simulate an email and classify the message as Spam or Not Spam.")

# ========== Email-Like Form ==========
with st.form("email_form"):
    col1, col2 = st.columns(2)
    with col1:
        sender = st.text_input("From", placeholder="e.g., john@example.com")
    with col2:
        recipient = st.text_input("To", placeholder="e.g., you@example.com")

    subject = st.text_input(
        "Subject", placeholder="e.g., Urgent: Update Your Account Info")
    body = st.text_area("Body", height=200,
                        placeholder="Write your message here...")

    submitted = st.form_submit_button("📬 Analyze Message")

# ========== Prediction ==========


def display_prediction(text):
    cleaned = clean_text(text)
    vect = vectorizer.transform([cleaned])
    prediction = model.predict(vect)[0]
    confidence = model.predict_proba(vect).max()
    label = "🚫 Spam" if prediction == 1 else "✅ Not Spam"

    st.subheader("🔍 Prediction Result")
    st.markdown(f"**Prediction:** {label}")
    st.markdown(f"**Confidence:** `{confidence * 100:.2f}%`")
    st.progress(confidence)


if submitted:
    if body.strip() == "":
        st.warning("Body cannot be empty.")
    else:
        full_email = f"{subject}\n{body}"  # Subject + body used as content
        display_prediction(full_email)

# ========== Optional: File Upload Section ==========
st.markdown("---")
st.subheader("📎 Or Upload a Message File")
uploaded_file = st.file_uploader("Upload a .txt or image file", type=[
                                 "txt", "jpg", "jpeg", "png"])

# Button to trigger analysis
if uploaded_file:
    extract_button = st.button("📥 Check Uploaded File")

    if extract_button:
        if uploaded_file.type.startswith("text"):
            raw_text = uploaded_file.read().decode("utf-8")
        elif uploaded_file.type.startswith("image"):
            image = Image.open(uploaded_file)
            raw_text = pytesseract.image_to_string(image)
        else:
            st.error("Unsupported file type")
            st.stop()

        st.subheader("📄 Extracted Text")
        st.write(raw_text)

        if raw_text.strip():
            display_prediction(raw_text)
        else:
            st.warning("No text found in the uploaded file.")
