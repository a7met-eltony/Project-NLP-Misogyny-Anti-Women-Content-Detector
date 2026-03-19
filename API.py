import streamlit as st
import pandas as pd
import re
import string
import warnings
warnings.filterwarnings('ignore')
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
import joblib

# ------------------- Download NLTK resources -------------------
nltk.data.path.append('./nltk_data')

@st.cache_resource
def download_nltk_data():
    resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}' if resource == 'punkt' else f'corpora/{resource}')
        except LookupError:
            nltk.download(resource)

download_nltk_data()

# ------------------- Preprocessing functions -------------------
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def remove_noise(text):
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\d+', '', text)
    return text.strip()

def preprocess_text(text):
    if not isinstance(text, str) or not text.strip():
        return ""
    text = remove_noise(text)
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    tokens = [stemmer.stem(t) for t in tokens]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

# ------------------- Load model safely -------------------
@st.cache_resource
def load_model_components():
    try:
        model = joblib.load('my_linear_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, vectorizer, scaler
    except FileNotFoundError as e:
        st.error(f"Error: Missing file - {e.filename}. Make sure all model files are in the same folder.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()

model, tfidf_vectorizer, scaler = load_model_components()

# ------------------- Streamlit Interface (English) -------------------
st.set_page_config(page_title="Misogyny Detector", page_icon="👩‍⚖️", layout="centered")

# Minia National University Logo - Working direct link (MNU circular blue logo)
st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
st.image("university_logo.jpg", width=250)
st.markdown("</div>", unsafe_allow_html=True)


# Bold Project Title at the very top
st.markdown("<h1 style='text-align: center; font-weight: bold; font-size: 40px; margin-bottom: 20px;'>Project NLP</h1>", unsafe_allow_html=True)





st.title("Misogyny & Anti-Women Content Detector")
st.markdown("### An intelligent system to classify text as misogynistic or safe towards women")
st.caption("Model trained on meme captions and English text data")
st.divider()

# Tab for Single Text and Batch CSV
tab1, tab2 = st.tabs(["Single Text Analysis", "Batch Prediction (CSV Upload)"])

with tab1:
    user_input = st.text_area(
        "Enter the text you want to analyze:",
        height=150,
        placeholder="Example: Women should stay in the kitchen..."
    )

    if st.button("Analyze Text", type="primary"):
        if user_input.strip():
            with st.spinner("Processing and analyzing the text..."):
                processed_text = preprocess_text(user_input)
                
                if not processed_text:
                    st.warning("The text became empty after processing. Try a more meaningful sentence.")
                else:
                    vectorized = tfidf_vectorizer.transform([processed_text])
                    scaled = scaler.transform(vectorized.toarray())
                    
                    prediction = model.predict(scaled)[0]
                    probability = model.predict_proba(scaled)[0]
                    
                    prob_misogynistic = probability[1] if len(probability) > 1 else 0
                    prob_safe = probability[0]
                    
                    st.divider()
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if prediction == 1:
                            st.error("🚨 **The text is misogynistic or contains bias against women**")
                            st.progress(prob_misogynistic)
                            st.metric("Misogyny Probability", f"{prob_misogynistic:.1%}")
                        else:
                            st.success("✅ **The text is safe and non-misogynistic**")
                            st.progress(prob_safe)
                            st.metric("Safety Probability", f"{prob_safe:.1%}")
                    
                    with col2:
                        st.info("**Processed Text:**")
                        st.code(processed_text, language=None)
                    
                    st.caption("Note: Best performance on English meme-style text.")
        else:
            st.warning("Please enter some text to analyze.")

with tab2:
    st.markdown("#### Upload a CSV file for batch prediction")
    st.info("The CSV must have a column named **'text'** containing the texts to analyze.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            if 'text' not in df.columns:
                st.error("Error: CSV must contain a column named 'text'.")
                st.stop()
            
            with st.spinner("Processing all texts in the CSV..."):
                # Preprocess all texts
                df['processed_text'] = df['text'].apply(preprocess_text)
                
                # Remove empty processed texts
                df = df[df['processed_text'] != ""]
                
                if df.empty:
                    st.warning("All texts became empty after processing. No predictions made.")
                else:
                    # Vectorize
                    vectorized = tfidf_vectorizer.transform(df['processed_text'])
                    scaled = scaler.transform(vectorized.toarray())
                    
                    # Predict
                    df['prediction'] = model.predict(scaled)
                    df['misogyny_probability'] = model.predict_proba(scaled)[:, 1]
                    df['safety_probability'] = model.predict_proba(scaled)[:, 0]
                    
                    # Map prediction to readable label
                    df['result'] = df['prediction'].apply(lambda x: "Misogynistic" if x == 1 else "Safe")
                    
                    # Display results
                    st.success("Batch prediction completed!")
                    st.dataframe(df[['text', 'result', 'misogyny_probability', 'safety_probability']].style.format({
                        'misogyny_probability': '{:.1%}',
                        'safety_probability': '{:.1%}'
                    }))
                    
                    # Download button for results
                    csv_output = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv_output,
                        file_name="misogyny_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"Error processing CSV: {str(e)}")

st.divider()
st.markdown("""
### About the Model
- **Model:** Logistic Regression
- **Vectorizer:** TF-IDF
- **Training Data:** Thousands of meme captions (misogynistic & non-misogynistic)
- **Expected Accuracy:** ~75-77% on test data
""")
st.info("Required files in the same folder: `my_linear_model.pkl`, `tfidf_vectorizer.pkl`, `scaler.pkl`")

# Developers Credit at the very bottom
st.markdown("---")
st.caption("**Developed by Ahmed Nasser & Mostafa Khalaf**")