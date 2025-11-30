import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

# Set page config
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🤖",
    layout="wide"
)

# Try to load improved model first, fallback to basic model
@st.cache_resource
def load_models():
    if os.path.exists('next_word_lstm_model_with_early_stopping.h5'):
        model = load_model('next_word_lstm_model_with_early_stopping.h5')
        model_type = "Improved Bidirectional LSTM"
    else:
        model = load_model('next_word_lstm.h5')
        model_type = "Basic LSTM"
    
    with open('tokenizer.pickle','rb') as handle:
        tokenizer = pickle.load(handle)
    
    return model, tokenizer, model_type

model, tokenizer, model_type = load_models()

# Function to predict the next word (Standard)
def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

# Temperature-based prediction
def predict_with_temperature(model, tokenizer, text, max_sequence_len, temperature=1.0):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]
    
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)[0]
    
    predicted = np.log(predicted + 1e-10) / temperature
    predicted = np.exp(predicted)
    predicted = predicted / np.sum(predicted)
    
    predicted_word_index = np.random.choice(len(predicted), p=predicted)
    
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

# Top-K predictions
def get_top_k_predictions(model, tokenizer, text, max_sequence_len, k=5):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]
    
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)[0]
    
    top_k_indices = np.argsort(predicted)[-k:][::-1]
    
    results = []
    for idx in top_k_indices:
        for word, index in tokenizer.word_index.items():
            if index == idx:
                results.append({
                    'word': word,
                    'probability': predicted[idx] * 100
                })
                break
    
    return results

# Generate complete sentence
def generate_sentence(model, tokenizer, seed_text, num_words=10, temperature=1.0):
    result = seed_text
    max_seq = model.input_shape[1] + 1
    
    for _ in range(num_words):
        next_word = predict_with_temperature(model, tokenizer, result, max_seq, temperature)
        if next_word is None:
            break
        result += " " + next_word
    
    return result

# Streamlit UI
st.title("🤖 Next Word Prediction with LSTM")
st.markdown(f"**Model:** {model_type}")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    prediction_mode = st.selectbox(
        "Prediction Mode",
        ["Standard", "Temperature Sampling", "Top-K Predictions", "Sentence Generation"]
    )
    
    if prediction_mode == "Temperature Sampling":
        temperature = st.slider("Temperature (Creativity)", 0.1, 2.0, 1.0, 0.1)
        st.info("Lower = Conservative | Higher = Creative")
    
    if prediction_mode == "Top-K Predictions":
        k_value = st.slider("Number of Predictions (K)", 3, 10, 5)
    
    if prediction_mode == "Sentence Generation":
        num_words = st.slider("Number of Words to Generate", 5, 20, 10)
        temperature = st.slider("Temperature", 0.1, 2.0, 1.0, 0.1)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    input_text = st.text_input(
        "Enter text:",
        "To be or not to",
        help="Type a few words and the model will predict what comes next"
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    predict_button = st.button("🔮 Predict", type="primary", use_container_width=True)

if predict_button and input_text:
    max_sequence_len = model.input_shape[1] + 1
    
    with st.spinner("Predicting..."):
        if prediction_mode == "Standard":
            next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
            st.success(f"**Next word:** {next_word}")
        
        elif prediction_mode == "Temperature Sampling":
            next_word = predict_with_temperature(model, tokenizer, input_text, max_sequence_len, temperature)
            st.success(f"**Next word (T={temperature}):** {next_word}")
        
        elif prediction_mode == "Top-K Predictions":
            predictions = get_top_k_predictions(model, tokenizer, input_text, max_sequence_len, k_value)
            st.subheader(f"Top {k_value} Predictions:")
            
            for i, pred in enumerate(predictions, 1):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"**{i}. {pred['word']}**")
                with col2:
                    st.progress(pred['probability']/100)
                    st.caption(f"{pred['probability']:.2f}%")
        
        elif prediction_mode == "Sentence Generation":
            sentence = generate_sentence(model, tokenizer, input_text, num_words, temperature)
            st.success("**Generated Sentence:**")
            st.write(f"_{sentence}_")

# Footer with examples
st.markdown("---")
st.subheader("💡 Try these examples:")
examples = [
    "To be or not to",
    "What is the",
    "I am",
    "The king of"
]
cols = st.columns(len(examples))
for i, example in enumerate(examples):
    if cols[i].button(example, key=f"ex_{i}"):
        st.rerun()

