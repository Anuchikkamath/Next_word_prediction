import streamlit as st
import tensorflow as tf
import numpy as np
import time
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.utils import to_categorical

# Set page title and layout
st.set_page_config(page_title="🔮 Next Word Predictor", layout="centered")

st.title("🔮 Next Word Predictor Using LSTM")
st.markdown("Enter a phrase, and the model will predict the next 5 words based on a ghost story.")

# -----------------------------
# The base story
# -----------------------------
story = '''When Mira took the job at the old Hillcrest Inn, she thought it was exactly the kind of quiet escape she needed. The stone walls, creaky wooden floors, and the heavy scent of lavender in the halls gave the place an oddly comforting, if eerie, charm. After everything she’d been through the past year, a little peace was all she asked for.
On her first day, Mrs. Hargrove, the stern and tight-lipped manager, handed Mira her uniform and schedule with little more than a grunt. As she turned to leave, Mrs. Hargrove paused and added, “Just stay off the third floor at night. Do your job, keep to the lower levels, and you’ll be fine.”
The warning struck Mira as strange. With barely twenty guests in the inn, the third floor was usually empty. She made a mental note of it—but as most people do with mysterious warnings, she ignored it by her third night.
Late that evening, unable to sleep, Mira wandered upstairs. The hallway on the third floor was noticeably colder, the light dimmer, as if the bulbs struggled to stay lit. She walked slowly until she reached Room 313—the only door without a nameplate. The keyhole had been painted over, and the door looked like it hadn’t been opened in years.
As she stood there, a soft whisper came from within. It was too faint to make out, but unmistakably real. She froze. Then the lights flickered, and a sudden coldness wrapped around her. Panic rising, she ran back downstairs, convincing herself it was nothing.
That night, around 2:17 a.m., the lamp beside her bed flickered and died. In the darkness, Mira saw her bedroom mirror fog up, slowly. A single word appeared:
"HELP." She leapt from her bed and turned on her phone flashlight. The mirror was clean. No fog, no word—nothing. But her heart wouldn’t stop racing.
The next morning, Mira asked Marcy, the housekeeper, about Room 313. Marcy hesitated, then whispered, “Years ago, a woman named Evelyn stayed there. Said she saw someone in the mirror every night—someone smiling. She started losing her mind. Then one day, she vanished. The room was locked from the inside. No one knows what happened.”
Despite the warnings, Mira felt drawn back to Room 313. That evening, she returned to the third floor. The door was shut. She reached out—and to her horror, it slowly creaked open on its own.
Dust coated every surface. The room was untouched. In the far corner stood an old, tall mirror. Its glass shimmered strangely, as if it were liquid, not solid. Mira stepped closer and stared into it.
Her reflection stared back. But then—it smiled. She didn’t.
Suddenly, her reflection moved on its own. It raised a hand and reached out. Before Mira could run, a cold grip snatched her wrist—from inside the mirror. She screamed, struggled, but the glass swallowed her whole.
The next morning, Room 313 was locked tight again. On the mirror’s surface, faintly etched in fog, was one last message:
“ONE OF US.” And now, if you walk by that room at night, you might hear whispering. And if the door opens... don’t look in the mirror.
You might not come back out.'''

# -----------------------------
# Preprocessing
# -----------------------------
text = story.lower()
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

input_sequences = []
for line in text.split("\n"):
    tokenized_line = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(tokenized_line)):
        n_gram_sequence = tokenized_line[:i + 1]
        input_sequences.append(n_gram_sequence)

max_len = max([len(seq) for seq in input_sequences])
padded = pad_sequences(input_sequences, maxlen=max_len, padding='pre')

x = padded[:, :-1]
y = padded[:, -1]
vocab_size = len(tokenizer.word_index) + 1
y = to_categorical(y, num_classes=vocab_size)

# -----------------------------
# Model Definition & Training
# -----------------------------
@st.cache_resource
def train_model():
    model = Sequential()
    model.add(Embedding(vocab_size, 100, input_length=max_len - 1))
    model.add(LSTM(50))
    model.add(Dense(vocab_size, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(x, y, epochs=150, verbose=0)
    return model

with st.spinner("Training the model... Please wait."):
    model = train_model()
st.success("Model ready!")

# -----------------------------
# Prediction Section
# -----------------------------
st.markdown("### ✏️ Try Predicting the Next 5 Words")

user_input = st.text_input("Start your phrase here:", value="Just stay off the third floor at night.")

if st.button("Predict Next Words"):
    generated_text = user_input

    for _ in range(5):
        token_list = tokenizer.texts_to_sequences([generated_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_len - 1, padding='pre')
        predicted_probs = model.predict(token_list, verbose=0)
        predicted_index = np.argmax(predicted_probs)

        # Map index to word
        output_word = ""
        for word, idx in tokenizer.word_index.items():
            if idx == predicted_index:
                output_word = word
                break

        generated_text += " " + output_word

    st.markdown("### 📝 Predicted Sentence")
    st.success(generated_text)
