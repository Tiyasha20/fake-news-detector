import joblib
import streamlit as st

st.set_page_config(page_title="Fake News Detector", page_icon="📰")

@st.cache_resource
def load_model():
    return joblib.load("fake_news_pipeline.joblib")

pipe = load_model()

st.title("📰 Fake News Detector")
st.write("Paste a news headline or full article text. The model will predict whether it's likely **Real** or **Fake**.")

user_text = st.text_area("Input text", height=200, placeholder="Paste headline and/or article body here...")

if st.button("Predict"):
    if not user_text.strip():
        st.warning("Please paste some text first.")
    else:
        proba = pipe.predict_proba([user_text])[0]
        pred  = pipe.predict([user_text])[0]
        confidence = float(proba[pred])
        label = "FAKE" if pred == 1 else "REAL" 
        st.subheader(f"Prediction: **{label}**")
        st.write(f"Confidence: **{confidence:.2%}**")
