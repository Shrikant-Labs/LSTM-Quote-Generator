
import streamlit as st
import numpy as np
import pickle
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LSTM Quote Generator",
    page_icon="✍️",
    layout="centered"
)


# ==========================================
# LOAD MODEL AND FILES
# ==========================================

@st.cache_resource
def load_resources():

    model = load_model("quote_generator.h5", compile=False)

    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    with open("max_context.pkl", "rb") as file:
        max_context = pickle.load(file)

    return model, tokenizer, max_context


model, tokenizer, max_context = load_resources()


# ==========================================
# NEXT WORD PREDICTION
# ==========================================


def predict_next_word(seed_text, temperature=1.0, top_k=5):

    token_list = tokenizer.texts_to_sequences([seed_text])[0]

    if not token_list:
        return None

    token_list = token_list[-max_context:]

    padded_sequence = pad_sequences(
        [token_list],
        maxlen=max_context,
        padding="pre",
        truncating="pre"
    )

    prediction = model.predict(padded_sequence, verbose=0)[0]

    prediction = np.asarray(prediction, dtype=np.float64)

    # ------------------------------------------
    # REMOVE OOV TOKEN FROM PREDICTIONS
    # ------------------------------------------

    oov_index = tokenizer.word_index.get(tokenizer.oov_token)

    if oov_index is not None and oov_index < len(prediction):
        prediction[oov_index] = 0

    # ------------------------------------------
    # GREEDY PREDICTION
    # ------------------------------------------

    if temperature <= 0.01:

        predicted_index = np.argmax(prediction)

    else:

        # Temperature scaling
        prediction = np.log(prediction + 1e-10) / temperature

        prediction = np.exp(prediction - np.max(prediction))

        prediction = prediction / np.sum(prediction)

        # Top-K sampling
        if top_k > 0:

            top_indices = np.argsort(prediction)[-top_k:]

            top_probabilities = prediction[top_indices]

            top_probabilities /= np.sum(top_probabilities)

            predicted_index = np.random.choice(
                top_indices,
                p=top_probabilities
            )

        else:

            predicted_index = np.random.choice(
                len(prediction),
                p=prediction
            )

    # ------------------------------------------
    # INDEX TO WORD
    # ------------------------------------------

    predicted_word = tokenizer.index_word.get(predicted_index)

    # Don't return OOV
    if predicted_word == tokenizer.oov_token:
        return None

    return predicted_word


    token_list = tokenizer.texts_to_sequences([seed_text])[0]

    if not token_list:
        return None

    # Keep only the latest context tokens
    token_list = token_list[-max_context:]

    padded_sequence = pad_sequences(
        [token_list],
        maxlen=max_context,
        padding="pre",
        truncating="pre"
    )

    prediction = model.predict(padded_sequence, verbose=0)[0]

    # Greedy prediction when temperature is very low
    if temperature <= 0.01:
        predicted_index = np.argmax(prediction)

    else:

        # Convert probabilities into temperature-scaled probabilities
        prediction = np.asarray(prediction, dtype=np.float64)

        prediction = np.log(prediction + 1e-10) / temperature

        prediction = np.exp(prediction - np.max(prediction))

        prediction = prediction / np.sum(prediction)

        # Top-k sampling
        if top_k > 0:

            top_indices = np.argsort(prediction)[-top_k:]

            top_probabilities = prediction[top_indices]

            top_probabilities = top_probabilities / np.sum(top_probabilities)

            predicted_index = np.random.choice(
                top_indices,
                p=top_probabilities
            )

        else:

            predicted_index = np.random.choice(
                len(prediction),
                p=prediction
            )

    # Convert predicted index back to word
    predicted_word = None

    for word, index in tokenizer.word_index.items():

        if index == predicted_index:
            predicted_word = word
            break

    return predicted_word


# ==========================================
# GENERATE TEXT
# ==========================================

def generate_quote(
    seed_text,
    num_words=30,
    temperature=0.7,
    top_k=5
):

    generated_text = seed_text.strip()

    for _ in range(num_words):

        next_word = predict_next_word(
            generated_text,
            temperature=temperature,
            top_k=top_k
        )

        if next_word is None:
            break

        generated_text += " " + next_word

    return generated_text


# ==========================================
# STREAMLIT UI
# ==========================================

st.title("✍️ LSTM Quote Generator")

st.markdown(
    """
    ### Generate text using your trained LSTM model

    Enter a starting phrase and let the model predict
    the next words one by one.
    """
)

st.divider()


# ==========================================
# USER INPUT
# ==========================================

seed_text = st.text_input(
    "Enter your starting phrase",
    placeholder="Example: Life is"
)


# ==========================================
# SETTINGS
# ==========================================

st.subheader("Generation Settings")

num_words = st.slider(
    "Number of words to generate",
    min_value=5,
    max_value=100,
    value=30
)

temperature = st.slider(
    "Temperature",
    min_value=0.1,
    max_value=1.5,
    value=0.7,
    step=0.1
)

top_k = st.slider(
    "Top-K words",
    min_value=1,
    max_value=20,
    value=5
)


# ==========================================
# GENERATE BUTTON
# ==========================================

if st.button("✨ Generate Quote", use_container_width=True):

    if not seed_text.strip():

        st.warning("Please enter a starting phrase.")

    else:

        with st.spinner("Generating your quote..."):

            generated_quote = generate_quote(
                seed_text=seed_text,
                num_words=num_words,
                temperature=temperature,
                top_k=top_k
            )

        st.success("Quote generated successfully!")

        st.subheader("Generated Quote")

        st.write(generated_quote)

        st.text_area(
            "Copy your generated quote",
            value=generated_quote,
            height=150
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Powered by TensorFlow, Keras and LSTM | "
    "Next Word Prediction"
)
