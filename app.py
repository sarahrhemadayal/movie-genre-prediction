import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from torchvision.models import ResNet50_Weights
from PIL import Image
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Movie Genre Predictor",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 48px;
    font-weight: bold;
    text-align: center;
    color: #FF6B6B;
    margin-bottom: 20px;
}
.sub-header {
    font-size: 24px;
    text-align: center;
    color: #4ECDC4;
    margin-bottom: 30px;
}
.genre-tag {
    display: inline-block;
    padding: 8px 16px;
    margin: 5px;
    border-radius: 20px;
    font-weight: bold;
    font-size: 16px;
}
.predicted-genre {
    background-color: #FFE66D;
    color: #000;
}
</style>
""", unsafe_allow_html=True)

# Define the model architecture (same as training)
def create_model():
    model = models.resnet50(weights=None, progress=True)
    model.fc = nn.Linear(2048, 25)  # 25 genre classes
    return model

# Load model with caching
@st.cache_resource
def load_model(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model()
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model = checkpoint
            
        model.to(device)
        model.eval()
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, device

# Load genre names (update this based on your train.csv columns)
@st.cache_data
def load_genres():
    genres = [
        'Action', 'Adventure', 'Animation', 'Comedy', 'Crime',
        'Documentary', 'Drama', 'Family', 'Fantasy', 'History',
        'Horror', 'Music', 'Mystery', 'Romance', 'Science Fiction',
        'Thriller', 'War', 'Western', 'Biography', 'Musical',
        'Sport', 'Film-Noir', 'News', 'Reality-TV', 'Talk-Show'
    ]
    return genres

# Image preprocessing
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((400, 400)),
        transforms.ToTensor(),
    ])
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0)
    
    return image_tensor

# Prediction function
def predict_genres(model, image_tensor, device, top_k=5):
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        outputs = torch.sigmoid(outputs)
        probabilities = outputs.cpu().numpy()[0]
    
    top_indices = np.argsort(probabilities)[-top_k:][::-1]
    top_probs = probabilities[top_indices]
    
    return top_indices, top_probs

# Main app
def main():
    st.markdown('<p class="main-header">🎬 Movie Poster Genre Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload a movie poster and discover its genres using AI</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        model_path = st.text_input(
            "Model Path",
            value="model.pth",
            help="Path to your trained PyTorch model"
        )
        
        top_k = st.slider(
            "Number of Predictions",
            min_value=1,
            max_value=10,
            value=5
        )
        
        threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.info(
            "This app uses a ResNet50 model trained on movie posters "
            "to predict movie genres. Upload any movie poster and get "
            "instant genre predictions with confidence scores."
        )
    
    genres = load_genres()
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Movie Poster")
        
        uploaded_file = st.file_uploader(
            "Choose a movie poster image",
            type=['jpg', 'jpeg', 'png']
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Movie Poster", use_container_width=True)
            
            if st.button("🔮 Predict Genres", type="primary", use_container_width=True):
                with st.spinner("Analyzing poster..."):
                    try:
                        model, device = load_model(model_path)
                        
                        if model is None:
                            st.error("Failed to load model. Please check the model path.")
                            return
                        
                        image_tensor = preprocess_image(image)
                        top_indices, top_probs = predict_genres(model, image_tensor, device, top_k)
                        
                        st.session_state['predictions'] = list(zip(top_indices, top_probs))
                        st.session_state['threshold'] = threshold
                        
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")
    
    with col2:
        st.subheader("🎯 Predictions")
        
        if 'predictions' in st.session_state:
            predictions = st.session_state['predictions']
            threshold = st.session_state['threshold']
            
            filtered_predictions = [(idx, prob) for idx, prob in predictions if prob >= threshold]
            
            if filtered_predictions:
                st.markdown("#### Predicted Genres:")
                tags_html = ""
                for idx, prob in filtered_predictions:
                    genre_name = genres[idx]
                    tags_html += f'<span class="genre-tag predicted-genre">{genre_name} ({prob:.2%})</span>'
                st.markdown(tags_html, unsafe_allow_html=True)
                
                st.markdown("---")
                st.markdown("#### Confidence Scores:")
                
                for idx, prob in predictions:
                    genre_name = genres[idx]
                    col_genre, col_conf = st.columns([3, 1])
                    
                    with col_genre:
                        st.write(f"**{genre_name}**")
                    with col_conf:
                        st.write(f"{prob:.2%}")
                    
                    st.progress(float(prob))
            else:
                st.warning(f"No predictions above {threshold:.0%} confidence threshold.")
        else:
            st.info("👈 Upload a movie poster and click 'Predict Genres' to see predictions")
    
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: #888;'>Built with Streamlit & PyTorch | "
        "Model: ResNet50 | 25 Movie Genres</p>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
