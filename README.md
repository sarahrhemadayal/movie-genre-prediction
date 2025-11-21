# 🎬 Movie Genre Predictor

A deep learning web application built with **Streamlit** and **PyTorch**, designed to predict movie genres based on movie posters.
The model is trained using the Movie Posters (Kaggle) dataset and the work of the contributors at Kaggle.

---

## 🚀 Features

* 📤 **Upload any movie poster** (JPG/PNG)
* 🤖 **ResNet50-based PyTorch model**
* 🎯 **Predicts top-K genres with confidence scores**
* 🎨 Clean UI with custom CSS
* ⚡ Uses **sigmoid multi-label classification**
* 📊 Displays progress bars, genre tags & confidence filtering
* 💾 Supports user-customizable model loading

---

## 🧠 Model & Dataset Details

* **Dataset**: Movie Posters (Kaggle) — [Link](https://www.kaggle.com/datasets/raman77768/movie-classifier)
* **Training Notebook**: Movie Classification (Kaggle) by ruohongyang — [Link](https://www.kaggle.com/code/ruohongyang/movie-classification)
* **Architecture**: ResNet50 (PyTorch)
* **Output Layer**: 25-class sigmoid (multi-label)
* **Input**: 400×400 RGB poster images
* **Activation**: Sigmoid for multi-label prediction

---

## 📂 Project Structure

```
movie-genre-predictor/
│
├── app.py                # Streamlit frontend
├── model.pth             # Trained PyTorch model (not included here)
├── requirements.txt      # List of Python dependencies
├── README.md             # Project documentation
└── assets/               # (Optional) images, poster samples
```

---

## ▶️ Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/sarahrhemadayal/movie-genre-predictor.git
cd movie-genre-predictor
```

### 2️⃣ Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate   # Mac/Linux  
venv\Scripts\activate      # Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🏃 Run the Application

```bash
streamlit run app.py
```

Visit [http://localhost:8501/](http://localhost:8501/) in your browser.

---

## 📥 Usage Instructions

1. Upload a **movie poster image** (JPG, PNG, JPEG).
2. Adjust:

   * **Top-K predictions**
   * **Confidence threshold**
3. Click **“Predict Genres”**
4. The app will show:

   * Highlighted top genres
   * Confidence scores
   * Progress bars

---

## 💡 How It Works

### 1. Preprocessing

* Converts image to RGB
* Resizes to (400×400)
* Transforms to tensor

### 2. Model Prediction

* Passes tensor through the ResNet50 model
* Applies sigmoid to obtain probabilities
* Selects Top-K based on probability

### 3. Output Rendering

* Displays genre tags with confidence
* Progress bars for each genre
* Filters by confidence threshold

---

## 📜 License

This project is licensed under the **MIT License** — feel free to use, modify, and share.

---

## 🙌 Acknowledgements

- Dataset by Raman Singh — [Movie Posters Dataset](https://www.kaggle.com/datasets/raman77768/movie-classifier)
- Training notebook by Ruohong Yang — [Movie Classification Notebook](https://www.kaggle.com/code/ruohongyang/movie-classification)
- Developed by **Sarah Rhem Adayal**

