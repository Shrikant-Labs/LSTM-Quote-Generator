# LSTM Quote Generator

An interactive text-generation application powered by a trained Long Short-Term Memory (LSTM) neural network. The application predicts the next word iteratively to generate quote-like text from a user-provided starting phrase.

## Live Demo

🚀 [Try the application here](YOUR_STREAMLIT_LIVE_LINK)

## Features

- Next-word prediction using a trained LSTM model
- Iterative text generation
- Adjustable generation length
- Temperature-based sampling
- Top-K sampling
- Interactive Streamlit interface

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Streamlit
- NLP
- LSTM Neural Networks

## Project Files

- `app.py` — Streamlit application and prediction pipeline
- `quote_generator.h5` — trained LSTM model
- `tokenizer.pkl` — tokenizer used during training
- `max_context.pkl` — maximum sequence context length
- `requirements.txt` — project dependencies

## How It Works

1. The user enters a starting phrase.
2. The tokenizer converts the text into numerical sequences.
3. The sequence is padded to the required input length.
4. The LSTM model predicts the next word.
5. The predicted word is appended to the prompt.
6. The process repeats to generate text.

## Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd LSTM-Quote-Generator
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

## Model

The project uses a trained LSTM neural network for next-word prediction. Text is generated autoregressively, where each predicted word becomes part of the input context for subsequent predictions.

## Author

Developed as an NLP / Deep Learning portfolio project.
