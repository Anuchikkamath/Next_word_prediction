# 🔮 Next Word Predictor Using LSTM  

An interactive **Streamlit application** that uses a **Recurrent Neural Network (LSTM)** to predict the next 5 words in a sequence.  
The model is trained on a custom **ghost story corpus**, making predictions spooky and context-aware. 👻  

---

## 📌 Features  

- 🧠 **LSTM-based Language Model** – Trains on the provided ghost story to learn word sequences  
- ✍️ **Next Word Prediction** – Predicts the next **5 words** given a user-input phrase  
- 🎨 **Streamlit UI** – Clean, interactive interface with real-time predictions  
- ⚡ **On-the-fly Model Training** – Trains when the app starts (cached for efficiency)  

---

## 🛠️ Tech Stack  

- **Frontend/UI**: Streamlit  
- **Deep Learning**: TensorFlow / Keras  
- **Model Architecture**:  
  - Embedding Layer (100 dimensions)  
  - LSTM Layer (50 units)  
  - Dense Softmax Output Layer  
- **Utilities**: NumPy, Time  

---

## 📂 Dataset  

Instead of using an external dataset, the app trains on a **built-in ghost story** (`story` variable).  
The text is tokenized and converted into **n-gram sequences** for supervised training.  

---

