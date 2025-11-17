import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time
import os
import sqlite3
import hashlib
import pandas as pd
from datetime import datetime
import json

# ============================================================
# DATABASE SETUP
# ============================================================
def init_db():
    """Initialize SQLite database with users and predictions tables"""
    conn = sqlite3.connect('retinal_clinic.db')
    c = conn.cursor()
    
    # Users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            email TEXT,
            full_name TEXT,
            date_of_birth TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Predictions history table
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            fundus_image_path TEXT,
            segmented_image_path TEXT,
            predicted_disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            all_probabilities TEXT,
            inference_time REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()

def hash_password(password):
    """Hash a password for storing"""
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password, stored_hash):
    """Verify a stored password against one provided by user"""
    return hash_password(password) == stored_hash

# ============================================================
# AUTHENTICATION FUNCTIONS
# ============================================================
def create_user(username, password, email="", full_name="", date_of_birth=""):
    """Create a new user in the database"""
    conn = sqlite3.connect('retinal_clinic.db')
    c = conn.cursor()
    
    try:
        password_hash = hash_password(password)
        c.execute('''
            INSERT INTO users (username, password_hash, email, full_name, date_of_birth)
            VALUES (?, ?, ?, ?, ?)
        ''', (username, password_hash, email, full_name, date_of_birth))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False  # Username already exists
    finally:
        conn.close()

def authenticate_user(username, password):
    """Authenticate a user"""
    conn = sqlite3.connect('retinal_clinic.db')
    c = conn.cursor()
    
    c.execute('SELECT id, password_hash FROM users WHERE username = ?', (username,))
    result = c.fetchone()
    conn.close()
    
    if result and verify_password(password, result[1]):
        return result[0]  # Return user_id
    return None

def get_user_history(user_id):
    """Get prediction history for a user"""
    conn = sqlite3.connect('retinal_clinic.db')
    c = conn.cursor()
    
    c.execute('''
        SELECT id, predicted_disease, confidence, created_at 
        FROM predictions 
        WHERE user_id = ? 
        ORDER BY created_at DESC
    ''', (user_id,))
    
    history = c.fetchall()
    conn.close()
    return history

def save_prediction(user_id, fundus_path, segmented_path, prediction_result):
    """Save prediction to database"""
    conn = sqlite3.connect('retinal_clinic.db')
    c = conn.cursor()
    
    c.execute('''
        INSERT INTO predictions 
        (user_id, fundus_image_path, segmented_image_path, predicted_disease, 
         confidence, all_probabilities, inference_time)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        user_id,
        fundus_path,
        segmented_path,
        prediction_result['predicted_label'],
        prediction_result['confidence'],
        json.dumps(prediction_result['all_probabilities']),
        prediction_result['inference_time']
    ))
    
    conn.commit()
    conn.close()

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Retinal Disease Classifier",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# SETTINGS & MODEL CONFIGURATION
# ============================================================
IMG_HEIGHT, IMG_WIDTH = 256, 256
LABEL_NAMES = ['AMD', 'Diabetic Retinopathy', 'Glaucoma', 'Normal']

# Paths to the BEST saved models
MODEL_PATHS = [
    '/home/ishaan/Desktop/SEM-7/Project/csvfiles/final_models/best_inceptionv3_fusion.keras',
    '/home/ishaan/Desktop/SEM-7/Project/csvfiles/final_models/best_xception_fusion.keras',
]

MODEL_NAMES = [
    'InceptionV3 Fusion', 
    'Xception Fusion'
]

# Color mapping for diseases
DISEASE_COLORS = {
    'AMD': '#FF6B6B',
    'Diabetic Retinopathy': '#4ECDC4',
    'Glaucoma': '#FFE66D',
    'Normal': '#95E1D3'
}

# Disease descriptions
DISEASE_INFO = {
    'AMD': {
        'full_name': 'Age-Related Macular Degeneration',
        'description': 'A progressive eye condition affecting the macula, leading to loss of central vision.',
        'symptoms': 'Blurred central vision, difficulty recognizing faces, straight lines appearing wavy.',
        'risk_factors': 'Age (50+), smoking, family history, cardiovascular disease.'
    },
    'Diabetic Retinopathy': {
        'full_name': 'Diabetic Retinopathy',
        'description': 'A diabetes complication that affects blood vessels in the retina.',
        'symptoms': 'Floaters, blurred vision, dark areas in vision, difficulty perceiving colors.',
        'risk_factors': 'Diabetes duration, poor blood sugar control, high blood pressure.'
    },
    'Glaucoma': {
        'full_name': 'Glaucoma',
        'description': 'A group of eye conditions that damage the optic nerve, often due to high eye pressure.',
        'symptoms': 'Gradual loss of peripheral vision, tunnel vision, eye pain, halos around lights.',
        'risk_factors': 'High eye pressure, family history, age (60+), thin corneas.'
    },
    'Normal': {
        'full_name': 'Normal Retina',
        'description': 'No signs of retinal disease detected. Retinal structure appears healthy.',
        'symptoms': 'None - healthy eye condition.',
        'risk_factors': 'Continue regular eye check-ups to maintain eye health.'
    }
}

# ============================================================
# MODEL LOADING WITH CACHING
# ============================================================
@st.cache_resource
def load_models():
    """Load all models once and cache them."""
    models = []
    with st.spinner('🔄 Loading AI models... This may take a moment.'):
        for path, name in zip(MODEL_PATHS, MODEL_NAMES):
            if not os.path.exists(path):
                st.error(f"❌ Model not found: {path}")
                continue
            try:
                model = tf.keras.models.load_model(path, compile=False)
                models.append(model)
                st.sidebar.success(f"✅ {name} loaded")
            except Exception as e:
                st.sidebar.error(f"❌ Failed to load {name}: {e}")
        
        if len(models) == 0:
            st.error("Failed to load any models. Please check model paths.")
            st.stop()
    
    return models

# ============================================================
# IMAGE PREPROCESSING
# ============================================================
def preprocess_image(image):
    """Preprocess PIL Image for model input."""
    # Resize
    img_resized = image.resize((IMG_WIDTH, IMG_HEIGHT))
    
    # Convert to array
    img_array = np.array(img_resized, dtype=np.float32)
    
    # Add batch dimension
    img_batch = np.expand_dims(img_array, axis=0)
    
    return img_batch

# ============================================================
# PREDICTION FUNCTION
# ============================================================
def predict_disease(fundus_img, segmented_img, models):
    """
    Performs ensemble classification on image pair.
    Returns: prediction results and timing info
    """
    start_time = time.time()
    
    # Preprocess images
    fundus_batch = preprocess_image(fundus_img)
    seg_batch = preprocess_image(segmented_img)
    input_data = [fundus_batch, seg_batch]
    
    # Get predictions from all models
    all_predictions = []
    individual_results = []
    
    for i, model in enumerate(models):
        pred = model.predict(input_data, verbose=0)[0]
        all_predictions.append(pred)
        
        pred_index = np.argmax(pred)
        individual_results.append({
            'model': MODEL_NAMES[i],
            'label': LABEL_NAMES[pred_index],
            'confidence': float(pred[pred_index]),
            'all_probs': {LABEL_NAMES[j]: float(pred[j]) for j in range(len(LABEL_NAMES))}
        })
    
    # Ensemble prediction (average)
    ensemble_pred = np.mean(np.stack(all_predictions, axis=0), axis=0)
    
    # Get final result
    predicted_class_index = np.argmax(ensemble_pred)
    predicted_label = LABEL_NAMES[predicted_class_index]
    confidence = float(ensemble_pred[predicted_class_index])
    
    # All probabilities
    all_probabilities = {LABEL_NAMES[i]: float(ensemble_pred[i]) for i in range(len(LABEL_NAMES))}
    
    inference_time = time.time() - start_time
    
    return {
        'predicted_label': predicted_label,
        'confidence': confidence,
        'all_probabilities': all_probabilities,
        'individual_results': individual_results,
        'inference_time': inference_time
    }

# ============================================================
# UI COMPONENTS
# ============================================================
def display_disease_info(disease):
    """Display disease information in an attractive format."""
    info = DISEASE_INFO[disease]
    color = DISEASE_COLORS[disease]
    
    st.markdown(f"""
    <div style="background-color: {color}22; padding: 20px; border-radius: 10px; border-left: 5px solid {color};">
        <h3 style="color: {color}; margin-top: 0;">📋 {info['full_name']}</h3>
        <p><strong>Description:</strong> {info['description']}</p>
        <p><strong>Common Symptoms:</strong> {info['symptoms']}</p>
        <p><strong>Risk Factors:</strong> {info['risk_factors']}</p>
    </div>
    """, unsafe_allow_html=True)

def display_prediction_card(result):
    """Display prediction result in a card format."""
    disease = result['predicted_label']
    confidence = result['confidence']
    color = DISEASE_COLORS[disease]
    
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, {color}44 0%, {color}22 100%); 
                padding: 30px; border-radius: 15px; text-align: center; 
                border: 3px solid {color}; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
        <h2 style="color: {color}; margin: 0; font-size: 2em;">🎯 Prediction</h2>
        <h1 style="color: #333; margin: 10px 0; font-size: 2.5em;">{disease}</h1>
        <h3 style="color: #666; margin: 0;">Confidence: {confidence*100:.2f}%</h3>
    </div>
    """, unsafe_allow_html=True)

def display_patient_history(user_id):
    """Display patient's prediction history"""
    history = get_user_history(user_id)
    
    if not history:
        st.info("No previous predictions found.")
        return
    
    st.markdown("### 📈 Your Prediction History")
    
    # Convert to DataFrame for better display
    df = pd.DataFrame(history, columns=['ID', 'Disease', 'Confidence', 'Date'])
    df['Date'] = pd.to_datetime(df['Date'])
    df['Confidence'] = (df['Confidence'] * 100).round(2)
    
    # Display statistics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Predictions", len(df))
    with col2:
        most_common = df['Disease'].mode()
        st.metric("Most Common", most_common[0] if len(most_common) > 0 else "N/A")
    with col3:
        avg_confidence = df['Confidence'].mean()
        st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
    
    # Display history table
    st.dataframe(
        df[['Disease', 'Confidence', 'Date']].sort_values('Date', ascending=False),
        use_container_width=True
    )
    
    # Simple chart
    st.markdown("#### Disease Distribution")
    disease_counts = df['Disease'].value_counts()
    st.bar_chart(disease_counts)

# ============================================================
# AUTHENTICATION PAGES
# ============================================================
def login_page():
    """Display login form"""
    st.markdown("""
    <div style="text-align: center; padding: 20px; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 30px;">
        <h1 style="color: white; margin: 0;">👁️ Retinal Disease Classifier</h1>
        <p style="color: #f0f0f0; margin: 5px 0;">AI-Powered Multimodal Ensemble Deep Learning System</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        with st.form("login_form"):
            st.markdown("### 🔐 Login")
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")
            
            if submit:
                if username and password:
                    user_id = authenticate_user(username, password)
                    if user_id:
                        st.session_state.user_id = user_id
                        st.session_state.username = username
                        st.session_state.page = "main"
                        st.rerun()
                    else:
                        st.error("Invalid username or password")
                else:
                    st.error("Please enter both username and password")
        
        st.markdown("---")
        st.markdown("Don't have an account?")
        if st.button("Sign Up"):
            st.session_state.page = "signup"
            st.rerun()

def signup_page():
    """Display signup form"""
    st.markdown("""
    <div style="text-align: center; padding: 20px; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 30px;">
        <h1 style="color: white; margin: 0;">👁️ Retinal Disease Classifier</h1>
        <p style="color: #f0f0f0; margin: 5px 0;">Create Your Account</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        with st.form("signup_form"):
            st.markdown("### 📝 Create Account")
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            confirm_password = st.text_input("Confirm Password", type="password")
            email = st.text_input("Email (optional)")
            full_name = st.text_input("Full Name (optional)")
            date_of_birth = st.date_input("Date of Birth (optional)")
            
            submit = st.form_submit_button("Create Account")
            
            if submit:
                if not username or not password:
                    st.error("Username and password are required")
                elif password != confirm_password:
                    st.error("Passwords do not match")
                else:
                    success = create_user(
                        username, 
                        password, 
                        email, 
                        full_name,
                        str(date_of_birth) if date_of_birth else ""
                    )
                    if success:
                        st.success("Account created successfully! Please login.")
                        st.session_state.page = "login"
                        st.rerun()
                    else:
                        st.error("Username already exists")
        
        st.markdown("---")
        st.markdown("Already have an account?")
        if st.button("Back to Login"):
            st.session_state.page = "login"
            st.rerun()

# ============================================================
# MAIN APPLICATION
# ============================================================
def main_app():
    """Main application after login"""
    # Header with user info
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(f"""
        <div style="text-align: center; padding: 20px; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 30px;">
            <h1 style="color: white; margin: 0;">👁️ Retinal Disease Classifier</h1>
            <p style="color: #f0f0f0; margin: 5px 0;">AI-Powered Multimodal Ensemble Deep Learning System</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"**Welcome, {st.session_state.username}!**")
        if st.button("🚪 Logout"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/visible.png", width=80)
        st.title("ℹ️ About")
        st.info("""
        This application uses an ensemble of deep learning models (InceptionV3 and Xception) 
        trained on fundus and segmented retinal images to classify four eye conditions:
        - Age-Related Macular Degeneration (AMD)
        - Diabetic Retinopathy
        - Glaucoma
        - Normal Retina
        """)
        
        st.warning("⚠️ **Disclaimer:** This tool is for research and educational purposes only. "
                   "Always consult a qualified ophthalmologist for medical diagnosis.")
        
        st.markdown("---")
        st.markdown("### 📊 Model Information")
        st.text(f"Image Size: {IMG_HEIGHT}x{IMG_WIDTH}")
        st.text(f"Models: {len(MODEL_NAMES)}")
        st.text("Architecture: Fusion")
        
        # Patient history in sidebar
        st.markdown("---")
        if st.button("📋 View My History"):
            st.session_state.show_history = True
        
        if st.button("🔍 New Analysis"):
            st.session_state.show_history = False
    
    # Load models
    models = load_models()
    
    # Show history or main app
    if st.session_state.get('show_history', False):
        display_patient_history(st.session_state.user_id)
        return
    
    # Main content
    st.markdown("### 📤 Upload Retinal Images")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🔴 Fundus Image")
        fundus_file = st.file_uploader(
            "Upload fundus retinal image",
            type=['png', 'jpg', 'jpeg'],
            key='fundus',
            help="Upload the original fundus photograph of the retina"
        )
        
        if fundus_file:
            fundus_img = Image.open(fundus_file).convert('RGB')
            st.image(fundus_img, caption='Fundus Image', use_container_width=True)
    
    with col2:
        st.markdown("#### 🔵 Segmented Image")
        segmented_file = st.file_uploader(
            "Upload segmented retinal image",
            type=['png', 'jpg', 'jpeg'],
            key='segmented',
            help="Upload the segmented version of the retina"
        )
        
        if segmented_file:
            segmented_img = Image.open(segmented_file).convert('RGB')
            st.image(segmented_img, caption='Segmented Image', use_container_width=True)
    
    # Prediction button
    st.markdown("---")
    
    if fundus_file and segmented_file:
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        with col_btn2:
            predict_button = st.button("🔬 Analyze Images", type="primary", use_container_width=True)
        
        if predict_button:
            with st.spinner('🧠 AI models are analyzing the images...'):
                # Perform prediction
                result = predict_disease(fundus_img, segmented_img, models)
                
                # Save prediction to database
                # For simplicity, we're saving file names. In production, you might want to save the actual files
                fundus_filename = f"fundus_{st.session_state.user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                segmented_filename = f"segmented_{st.session_state.user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                
                save_prediction(
                    st.session_state.user_id,
                    fundus_filename,
                    segmented_filename,
                    result
                )
            
            st.success(f"✅ Analysis complete in {result['inference_time']*1000:.0f}ms")
            
            st.markdown("---")
            
            # Display main prediction
            st.markdown("## 🎯 Diagnosis Result")
            display_prediction_card(result)
            
            st.markdown("---")
            
            # Display probability distribution
            st.markdown("## 📊 Probability Distribution")
            
            # Create columns for probability bars
            prob_data = result['all_probabilities']
            sorted_diseases = sorted(prob_data.items(), key=lambda x: x[1], reverse=True)
            
            for disease, prob in sorted_diseases:
                col_label, col_bar = st.columns([1, 4])
                with col_label:
                    st.markdown(f"**{disease}**")
                with col_bar:
                    st.progress(prob)
                    st.caption(f"{prob*100:.2f}%")
            
            st.markdown("---")
            
            # Individual model predictions
            st.markdown("## 🤖 Individual Model Predictions")
            
            cols = st.columns(len(result['individual_results']))
            for i, model_result in enumerate(result['individual_results']):
                with cols[i]:
                    st.markdown(f"### {model_result['model']}")
                    st.metric(
                        label="Prediction",
                        value=model_result['label'],
                        delta=f"{model_result['confidence']*100:.1f}%"
                    )
                    
                    with st.expander("View All Probabilities"):
                        for disease, prob in model_result['all_probs'].items():
                            st.text(f"{disease}: {prob*100:.2f}%")
            
            st.markdown("---")
            
            # Disease information
            st.markdown("## 📚 About This Condition")
            display_disease_info(result['predicted_label'])
            
            # Download results
            st.markdown("---")
            st.markdown("### 💾 Export Results")
            
            import json
            results_json = json.dumps(result, indent=2)
            st.download_button(
                label="📥 Download Results (JSON)",
                data=results_json,
                file_name="prediction_results.json",
                mime="application/json"
            )
    
    else:
        st.info("👆 Please upload both fundus and segmented images to begin analysis.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; padding: 20px;">
        <p>Developed with ❤️ using TensorFlow & Streamlit</p>
        <p style="font-size: 0.8em;">Ensemble Deep Learning for Retinal Disease Classification</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# RUN APPLICATION
# ============================================================
def main():
    # Initialize database
    init_db()
    
    # Initialize session state
    if 'page' not in st.session_state:
        st.session_state.page = "login"
    if 'user_id' not in st.session_state:
        st.session_state.user_id = None
    if 'username' not in st.session_state:
        st.session_state.username = None
    
    # Route to appropriate page
    if st.session_state.page == "login":
        login_page()
    elif st.session_state.page == "signup":
        signup_page()
    elif st.session_state.page == "main" and st.session_state.user_id:
        main_app()
    else:
        login_page()

if __name__ == "__main__":
    main()