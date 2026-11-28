import streamlit as st
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

## background color
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(
            135deg,
            #DCE6F1,
            #F5EEF8,
            #E8F8F5
        );
    }
    </style>
    """, unsafe_allow_html=True)


st.logo('lyric_logo.jpeg',  size="large")



st.title('Mood2Melody')

st.write('''🎶 **Welcome to your very own AI Lyric Studio!** 🎤

✨ Hey, aspiring lyricist! Ever dreamed of writing your own song or lyrics?

Well, now you can! 😍

Let AI turn your imagination into lyrics. Just give it a starting line, sit back, and watch the magic unfold!🪄

🎼 **Your words, your creativity, your song. Let's create something unforgettable!**''')
## input to model

lyric = st.text_input("Start of the lyrics should be: ")

n_words = st.number_input("Enter the lyric length you want:",min_value= 10, max_value=100 )


# 1. Load the saved LSTM model
model = tf.keras.models.load_model("lyrics_lstm.keras")

# 2. Load the saved tokenizer dictionary
with open("tokenizer.pkl", "rb") as f:
  tokenizer = pickle.load(f)

# 3. Restore total_words (needed for padding)
total_words = len(tokenizer.word_index) + 1

if st.button("Help Me", type = "primary",icon_position= 'right',icon = '😎'):
    st.write('''Application can generate only English language!
Example if you're in a mood\n
😊 Happy   - Yeah, we’re running on joy, never looking back
\n💔 Sad   - Sometimes silence hurts more than goodbye
\n😡 Angry - You broke promises like they meant nothing

📋Note : 
1. Application doesn't store any lyric which you generated 
2. Everytime generates a new lyrics, you cannot expect the previous/same lyrics again.
3. Give atleast 5-6 words for better lyrics
4. To generate lyrics click the button "I wanna see magic!!🤩"

''')



if st.button("I wanna see magic!!", type = "secondary",icon_position= 'right',icon = '🤩'):
    

    st.write("Let me capture your emotion , Your lyrics are on the way!! 🎶🎶")

    # 4. prediction function
    def generate_lyrics(seed_text, next_words, temperature=0.8):

        if seed_text:
    
            output_text = seed_text.lower()

            for _ in range(next_words):

                # Convert seed text into tokens
                token_list = tokenizer.texts_to_sequences(
                    [output_text])[0]

                # Keep only the last 10 words
                token_list = token_list[-total_words:]

                # Apply padding
                token_list = pad_sequences(
                    [token_list],maxlen=total_words,padding='pre')
                

                # Predict next word probabilities
                predictions = model.predict(
                    token_list,
                    verbose=0)[0]

                # Apply temperature
                predictions = np.log(
                    np.maximum(predictions, 1e-10)) / temperature

                predictions = np.exp(
                    predictions - np.max(predictions))

                predictions = predictions / np.sum(predictions)

                # Select next word
                predicted_index = np.random.choice(
                    len(predictions),
                    p=predictions)

                # Convert token back into word
                output_word = tokenizer.index_word.get(
                    predicted_index,
                    "")

                if not output_word:
                    break

                output_text += " " + output_word

            return output_text



    # 5. Generate new lyrics!
    generated = generate_lyrics(
        seed_text=lyric,
        
        next_words=n_words,
        temperature=0.8,
    )

    st.write(generated)
    
    st.write("Total length of generated lyrics: ",len(generated.split()))

    

