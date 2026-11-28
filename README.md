
# Lyric Generation using LSTM

## Project Overview

This project implements an NLP-based lyric generation system using an LSTM (Long Short-Term Memory) neural network. The model learns word sequences and patterns from Taylor Swift song lyrics and generates new text by predicting the next word based on the given input.

## Dataset

- **Dataset:** Taylor Swift Song Lyrics
- **Original Dataset Size:** 16,284 records
- **Extracted Chorus Lines:** 5,798
- **Vocabulary Size:** 3,091 unique words

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- NLP
- LSTM

## Project Workflow

1. **Data Collection:** Collected Taylor Swift song lyrics dataset.
2. **Data Extraction:** Extracted chorus lines from the original dataset.
3. **Text Preprocessing:** Cleaned and prepared the lyrics for model training.
4. **Tokenization:** Converted words into numerical tokens using Keras Tokenizer.
5. **Sequence Generation:** Created input sequences and target words for next-word prediction.
6. **Padding:** Applied sequence padding to maintain uniform input length.
7. **Model Building:** Developed an LSTM model using Embedding, LSTM, and Dense layers.
8. **Model Training:** Trained the model using Adam optimizer and categorical cross-entropy loss.
9. **Lyric Generation:** Generated lyrics by predicting subsequent words from user-provided seed text.

## Model Architecture

The model uses the following layers:

- **Embedding Layer:** Converts word indices into dense vector representations.
- **LSTM Layer:** Learns sequential patterns and relationships between words.
- **Dense Layer:** Predicts the probability of the next word using Softmax activation.

## Model Training

- **Epochs:** 60
- **Optimizer:** Adam
- **Loss Function:** Categorical Cross-Entropy
- **Training Accuracy:** 85.97%
- **Validation Accuracy:** 36.23%

*Note: The model shows a gap between training and validation performance, indicating overfitting.*

## Lyric Generation

The model accepts a seed text as input and predicts subsequent words one at a time.

Temperature-based sampling is used to control the randomness of word selection during generation.

Example:

**Input:**
```text
I remember when
```

**Output:**
```text
I remember when ...
```

*Generated output depends on the trained model.*

## Project Structure

```text
Lyric-Generation-LSTM/
│
├── lyric_generation.ipynb
├── dataset.csv
├── model_lstm.keras
├── tokenizer.pkl
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install tensorflow numpy pandas
```

## How to Run

1. Clone the repository:

```bash
git clone <your-repository-link>
```

2. Navigate to the project folder:

```bash
cd Lyric-Generation-LSTM
```

3. Install dependencies:

```bash
pip install tensorflow numpy pandas
```

4. Open and run the Jupyter Notebook:

```bash
jupyter notebook
```

## Key Learnings

- Text preprocessing and tokenization.
- Creating input sequences for next-word prediction.
- Understanding Embedding and LSTM layers.
- Training deep learning models for NLP tasks.
- Implementing temperature-based sampling for text generation.

## Future Improvements

- Reduce overfitting through regularization and dropout.
- Experiment with different LSTM architectures.
- Improve text generation quality.
- Explore attention mechanisms and Transformer-based models.
