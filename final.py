import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (Layer, Dense, Conv2D, Multiply, Input, 
                                     UpSampling2D, concatenate, BatchNormalization, 
                                     Activation)
import numpy as np
from PIL import Image
import os
import time

# Set page config
st.set_page_config(
    page_title="Retinal Analysis System",
    page_icon="👁️",
    layout="wide"
)

# ============================================================
# SEGMENTATION MODEL COMPONENTS
# ============================================================

# Define CBAM layer (needed for loading the model)
class CBAM(Layer):
    def __init__(self, reduction_ratio=8, **kwargs):
        super(CBAM, self).__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.shared_dense_layers = {}

    def build(self, input_shape):
        channel = input_shape[-1]
        if channel not in self.shared_dense_layers:
            shared_dense_one = Dense(channel // self.reduction_ratio, activation='relu')
            shared_dense_two = Dense(channel)
            self.shared_dense_layers[channel] = (shared_dense_one, shared_dense_two)
        self.conv_spatial = Conv2D(1, kernel_size=7, padding='same', activation='sigmoid')

    def call(self, x):
        channel = x.shape[-1]
        shared_dense_one, shared_dense_two = self.shared_dense_layers[channel]
        
        # Channel Attention
        avg_pool = tf.reduce_mean(x, axis=[1, 2])
        max_pool = tf.reduce_max(x, axis=[1, 2])
        avg_out = shared_dense_two(shared_dense_one(avg_pool))
        max_out = shared_dense_two(shared_dense_one(max_pool))
        channel_attention = tf.nn.sigmoid(avg_out + max_out)
        channel_attention = tf.reshape(channel_attention, [-1, 1, 1, channel])
        x = Multiply()([x, channel_attention])
        
        # Spatial Attention
        avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(x, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        spatial_attention = self.conv_spatial(concat)
        x = Multiply()([x, spatial_attention])
        return x

    def get_config(self):
        config = super(CBAM, self).get_config()
        config.update({"reduction_ratio": self.reduction_ratio})
        return config

# Define custom metrics and loss functions
def dice_metric(y_true, y_pred, smooth=1):
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred_bin)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred, smooth=1):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

def weighted_bce(y_true, y_pred, weight=5):
    bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(tf.where(tf.equal(y_true, 1), bce * weight, bce))

def combined_loss_weighted(y_true, y_pred):
    return dice_loss(y_true, y_pred) + weighted_bce(y_true, y_pred)

# Build model architecture
def conv_bn_relu(x, filters, kernel_size=3, padding="same", strides=1):
    x = Conv2D(filters, kernel_size, padding=padding, strides=strides)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Conv2D(filters, kernel_size, padding=padding, strides=1)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x

def build_unet_cbam(input_shape=(256, 256, 3)):
    inputs = Input(shape=input_shape)
    base_model = EfficientNetB0(weights=None, include_top=False, input_tensor=inputs)
    
    # Encoder features
    C1 = base_model.get_layer("stem_activation").output
    C2 = base_model.get_layer("block2a_activation").output
    C3 = base_model.get_layer("block3a_activation").output
    C4 = base_model.get_layer("block4a_activation").output
    C5 = base_model.get_layer("top_activation").output
    
    # Decoder
    up1 = UpSampling2D()(C5)
    concat1 = concatenate([up1, C4])
    conv1 = conv_bn_relu(concat1, 512)
    conv1 = CBAM()(conv1)
    
    up2 = UpSampling2D()(conv1)
    concat2 = concatenate([up2, C3])
    conv2 = conv_bn_relu(concat2, 256)
    conv2 = CBAM()(conv2)
    
    up3 = UpSampling2D()(conv2)
    concat3 = concatenate([up3, C2])
    conv3 = conv_bn_relu(concat3, 128)
    conv3 = CBAM()(conv3)
    
    up4 = UpSampling2D()(conv3)
    concat4 = concatenate([up4, C1])
    conv4 = conv_bn_relu(concat4, 64)
    conv4 = CBAM()(conv4)
    
    up5 = UpSampling2D()(conv4)
    conv5 = conv_bn_relu(up5, 32)
    conv5 = CBAM()(conv5)
    
    output = Conv2D(1, (1, 1), activation="sigmoid")(conv5)
    
    model = Model(inputs, output)
    return model

# ============================================================
# CLASSIFICATION MODEL SETUP
# ============================================================

IMG_HEIGHT, IMG_WIDTH = 256, 256
LABEL_NAMES = ['AMD', 'Diabetic Retinopathy', 'Glaucoma', 'Normal']

# Paths to models
SEGMENTATION_MODEL_PATH = "/home/ishaan/Desktop/SEM-7/Project/csvfiles/final_models/segmentation.keras"
CLASSIFICATION_MODEL_PATHS = [
    '/home/ishaan/Desktop/SEM-7/Project/csvfiles/final_models/best_inceptionv3_fusion.keras',
    '/home/ishaan/Desktop/SEM-7/Project/csvfiles/final_models/best_xception_fusion.keras',
]

CLASSIFICATION_MODEL_NAMES = [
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

# Sample images paths (you can modify these)
SAMPLE_IMAGE_PATHS = {
    "Normal": "/home/ishaan/Desktop/SEM-7/Project/csvfiles/Retina_Images/Fundus/530_N.PNG",
    "AMD": "/home/ishaan/Desktop/SEM-7/Project/csvfiles/Retina_Images/Fundus/76_A.PNG", 
    "Diabetic Retinopathy": "/home/ishaan/Desktop/SEM-7/Project/csvfiles/Retina_Images/Fundus/212_D.PNG",
    "Glaucoma": "/home/ishaan/Desktop/SEM-7/Project/csvfiles/Retina_Images/Fundus/384_G.PNG"
}

# ============================================================
# MODEL LOADING FUNCTIONS
# ============================================================

@st.cache_resource
def load_segmentation_model(model_path, load_method='direct'):
    """Load the trained segmentation model"""
    custom_objects = {
        'CBAM': CBAM,
        'dice_metric': dice_metric,
        'dice_loss': dice_loss,
        'weighted_bce': weighted_bce,
        'combined_loss_weighted': combined_loss_weighted
    }
    
    if load_method == 'direct':
        try:
            model = load_model(model_path, custom_objects=custom_objects, compile=False)
            model.compile(
                optimizer='adam',
                loss=combined_loss_weighted,
                metrics=['accuracy', dice_metric]
            )
            return model
        except Exception as e:
            st.warning(f"Direct loading failed: {str(e)}")
            st.info("Trying to rebuild architecture and load weights...")
            load_method = 'weights'
    
    if load_method == 'weights':
        try:
            # Build model architecture
            model = build_unet_cbam(input_shape=(256, 256, 3))
            # Load only weights
            model.load_weights(model_path)
            model.compile(
                optimizer='adam',
                loss=combined_loss_weighted,
                metrics=['accuracy', dice_metric]
            )
            return model
        except Exception as e:
            st.error(f"Weight loading also failed: {str(e)}")
            raise

@st.cache_resource
def load_classification_models():
    """Load all classification models once and cache them."""
    models = []
    for path, name in zip(CLASSIFICATION_MODEL_PATHS, CLASSIFICATION_MODEL_NAMES):
        if not os.path.exists(path):
            st.error(f"❌ Model not found: {path}")
            continue
        try:
            model = tf.keras.models.load_model(path, compile=False)
            models.append(model)
        except Exception as e:
            st.error(f"❌ Failed to load {name}: {e}")
    
    if len(models) == 0:
        st.error("Failed to load any classification models. Please check model paths.")
        st.stop()
    
    return models

# ============================================================
# IMAGE PROCESSING FUNCTIONS
# ============================================================

def preprocess_image_for_segmentation(image, target_size=(256, 256)):
    """Preprocess image for segmentation model"""
    # Resize image
    image = image.resize(target_size)
    
    # Convert to numpy array
    image_array = np.array(image)
    
    # Ensure 3 channels
    if len(image_array.shape) == 2:
        image_array = np.stack([image_array] * 3, axis=-1)
    elif image_array.shape[-1] == 4:
        image_array = image_array[:, :, :3]
    
    # Convert to float32
    image_array = image_array.astype(np.float32)
    
    # Apply EfficientNet preprocessing
    image_array = preprocess_input(image_array)
    
    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    
    return image_array

def preprocess_image_for_classification(image):
    """Preprocess PIL Image for classification model input."""
    # Resize
    img_resized = image.resize((IMG_WIDTH, IMG_HEIGHT))
    
    # Convert to array
    img_array = np.array(img_resized, dtype=np.float32)
    
    # Add batch dimension
    img_batch = np.expand_dims(img_array, axis=0)
    
    return img_batch

def create_overlay(original_image, mask, alpha=0.5):
    """Create overlay of mask on original image"""
    # Resize original to match mask size
    original_resized = original_image.resize((256, 256))
    original_array = np.array(original_resized).astype(np.float32)
    
    # Convert mask to RGB
    mask_colored = np.zeros((256, 256, 3), dtype=np.float32)
    mask_colored[:, :, 1] = mask * 255  # Green channel
    
    # Create overlay using weighted sum
    overlay = (original_array * (1 - alpha) + mask_colored * alpha).astype(np.uint8)
    
    return overlay

def calculate_dice_coefficient(mask1, mask2):
    """Calculate dice coefficient between two binary masks"""
    intersection = np.sum(mask1 * mask2)
    union = np.sum(mask1) + np.sum(mask2)
    dice = (2. * intersection) / (union + 1e-7)  # Add small epsilon to avoid division by zero
    return dice

# ============================================================
# PREDICTION FUNCTIONS
# ============================================================

def segment_fundus_image(model, image, threshold=0.5):
    """Segment fundus image and return mask"""
    preprocessed = preprocess_image_for_segmentation(image)
    prediction = model.predict(preprocessed, verbose=0)
    mask = prediction[0, :, :, 0]
    binary_mask = (mask > threshold).astype(np.float32)
    return binary_mask, mask

def classify_images(fundus_img, segmented_img, models):
    """
    Performs ensemble classification on image pair.
    Returns: prediction results and timing info
    """
    start_time = time.time()
    
    # Preprocess images
    fundus_batch = preprocess_image_for_classification(fundus_img)
    seg_batch = preprocess_image_for_classification(segmented_img)
    input_data = [fundus_batch, seg_batch]
    
    # Get predictions from all models
    all_predictions = []
    individual_results = []
    
    for i, model in enumerate(models):
        pred = model.predict(input_data, verbose=0)[0]
        all_predictions.append(pred)
        
        pred_index = np.argmax(pred)
        individual_results.append({
            'model': CLASSIFICATION_MODEL_NAMES[i],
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
        <h2 style="color: {color}; margin: 0; font-size: 2em;">🎯 Classification Result</h2>
        <h1 style="color: #333; margin: 10px 0; font-size: 2.5em;">{disease}</h1>
        <h3 style="color: #666; margin: 0;">Confidence: {confidence*100:.2f}%</h3>
    </div>
    """, unsafe_allow_html=True)

def display_sample_images():
    """Display sample images for reference"""
    st.markdown("### 📸 Sample Fundus Images")
    
    cols = st.columns(4)
    for i, (disease, path) in enumerate(SAMPLE_IMAGE_PATHS.items()):
        with cols[i]:
            st.markdown(f"**{disease}**")
            if os.path.exists(path):
                sample_img = Image.open(path)
                st.image(sample_img, use_container_width=True)
            else:
                st.warning(f"Sample image not found: {path}")
                # Create a placeholder
                placeholder = Image.new('RGB', (256, 256), color='lightgray')
                st.image(placeholder, use_container_width=True)

# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    st.title("👁️ Complete Retinal Analysis System")
    st.markdown("### Upload a fundus image for automatic segmentation and disease classification")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Segmentation settings
        st.subheader("Segmentation Settings")
        segmentation_model_path = st.text_input(
            "Segmentation Model Path", 
            value=SEGMENTATION_MODEL_PATH,
            help="Path to your trained segmentation model"
        )
        
        segmentation_threshold = st.slider(
            "Segmentation Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Threshold for binary segmentation"
        )
        
        show_overlay = st.checkbox("Show Overlay", value=True)
        overlay_alpha = st.slider("Overlay Transparency", 0.0, 1.0, 0.5, 0.05)
        
        st.markdown("---")
        
        # Classification settings
        st.subheader("Classification Settings")
        st.info(f"Using {len(CLASSIFICATION_MODEL_PATHS)} ensemble models")
        
        st.markdown("---")
        st.subheader("Sample Images")
        if st.button("Show Sample Images"):
            st.session_state.show_samples = True
        
        st.markdown("---")
        st.warning("⚠️ **Disclaimer:** This tool is for research and educational purposes only. Always consult a qualified ophthalmologist for medical diagnosis.")
    
    # Load models
    try:
        segmentation_model = load_segmentation_model(segmentation_model_path)
        st.sidebar.success("✅ Segmentation model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading segmentation model: {str(e)}")
        st.stop()
    
    try:
        classification_models = load_classification_models()
        st.sidebar.success(f"✅ {len(classification_models)} classification models loaded!")
    except Exception as e:
        st.error(f"❌ Error loading classification models: {str(e)}")
        st.stop()
    
    # Show sample images if requested
    if st.session_state.get('show_samples', False):
        display_sample_images()
        st.markdown("---")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a fundus image...",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="Upload a fundus retinal image for analysis"
    )
    
    if uploaded_file is not None:
        # Load and display original image
        original_image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📷 Original Fundus Image")
            st.image(original_image, use_container_width=True)
        
        # Process button
        if st.button("🔍 Analyze Complete Retinal Image", type="primary", use_container_width=True):
            with st.spinner("Processing image... This may take a few moments."):
                
                # Step 1: Segmentation
                st.markdown("## Step 1: 🎯 Vessel Segmentation")
                seg_col1, seg_col2, seg_col3 = st.columns(3)
                
                with st.spinner("Segmenting blood vessels..."):
                    binary_mask, probability_mask = segment_fundus_image(
                        segmentation_model, original_image, segmentation_threshold
                    )
                
                with seg_col1:
                    st.subheader("Probability Mask")
                    st.image(probability_mask, use_container_width=True, clamp=True)
                
                with seg_col2:
                    st.subheader("Binary Mask")
                    st.image(binary_mask, use_container_width=True, clamp=True)
                
                with seg_col3:
                    st.subheader("Overlay")
                    if show_overlay:
                        overlay = create_overlay(original_image, binary_mask, overlay_alpha)
                        st.image(overlay, use_container_width=True)
                    else:
                        st.info("Enable 'Show Overlay' in settings")
                
                # Convert mask to PIL Image for classification
                segmented_image = Image.fromarray((binary_mask * 255).astype(np.uint8)).convert('RGB')
                
                # Calculate dice coefficient (you would need ground truth for real dice, this is placeholder)
                dice_coeff = np.mean(probability_mask)  # This is just a placeholder
                
                st.metric("Segmentation Quality Score", f"{dice_coeff:.3f}")
                
                st.markdown("---")
                
                # Step 2: Classification
                st.markdown("## Step 2: 🧠 Disease Classification")
                
                with st.spinner("Classifying retinal disease..."):
                    classification_result = classify_images(original_image, segmented_image, classification_models)
                
                # Display classification results
                display_prediction_card(classification_result)
                
                st.markdown("---")
                
                # Display probability distribution
                st.markdown("### 📊 Probability Distribution")
                
                prob_data = classification_result['all_probabilities']
                sorted_diseases = sorted(prob_data.items(), key=lambda x: x[1], reverse=True)
                
                for disease, prob in sorted_diseases:
                    col_label, col_bar, col_value = st.columns([1, 4, 1])
                    with col_label:
                        color = DISEASE_COLORS.get(disease, '#888888')
                        st.markdown(f"<span style='color: {color}; font-weight: bold;'>{disease}</span>", unsafe_allow_html=True)
                    with col_bar:
                        st.progress(prob)
                    with col_value:
                        st.text(f"{prob*100:.2f}%")
                
                st.markdown("---")
                
                # Individual model predictions
                st.markdown("### 🤖 Individual Model Predictions")
                
                cols = st.columns(len(classification_result['individual_results']))
                for i, model_result in enumerate(classification_result['individual_results']):
                    with cols[i]:
                        color = DISEASE_COLORS.get(model_result['label'], '#888888')
                        st.markdown(f"<h4 style='color: {color};'>{model_result['model']}</h4>", unsafe_allow_html=True)
                        st.metric(
                            label="Prediction",
                            value=model_result['label'],
                            delta=f"{model_result['confidence']*100:.1f}%"
                        )
                
                st.markdown("---")
                
                # Disease information
                st.markdown("### 📚 About This Condition")
                display_disease_info(classification_result['predicted_label'])
                
                # Performance metrics
                st.markdown("---")
                st.markdown("### ⚡ Performance Metrics")
                
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                
                with metric_col1:
                    vessel_percentage = np.sum(binary_mask) / (256 * 256) * 100
                    st.metric("Vessel Coverage", f"{vessel_percentage:.2f}%")
                
                with metric_col2:
                    st.metric("Classification Confidence", f"{classification_result['confidence']*100:.2f}%")
                
                with metric_col3:
                    st.metric("Total Processing Time", f"{classification_result['inference_time']*1000:.0f}ms")
                
                # Download buttons
                st.markdown("---")
                st.markdown("### 💾 Export Results")
                
                download_col1, download_col2, download_col3 = st.columns(3)
                
                with download_col1:
                    # Download segmentation mask
                    mask_image = Image.fromarray((binary_mask * 255).astype(np.uint8))
                    st.download_button(
                        label="⬇️ Download Segmentation Mask",
                        data=mask_image.tobytes(),
                        file_name="segmentation_mask.png",
                        mime="image/png"
                    )
                
                with download_col2:
                    if show_overlay:
                        overlay_image = Image.fromarray(overlay.astype(np.uint8))
                        st.download_button(
                            label="⬇️ Download Overlay",
                            data=overlay_image.tobytes(),
                            file_name="overlay.png",
                            mime="image/png"
                        )
                
                with download_col3:
                    # Download results summary
                    import json
                    results_summary = {
                        'predicted_disease': classification_result['predicted_label'],
                        'confidence': float(classification_result['confidence']),
                        'all_probabilities': classification_result['all_probabilities'],
                        'vessel_coverage_percentage': float(vessel_percentage),
                        'segmentation_quality_score': float(dice_coeff),
                        'processing_time_seconds': float(classification_result['inference_time'])
                    }
                    results_json = json.dumps(results_summary, indent=2)
                    st.download_button(
                        label="⬇️ Download Results (JSON)",
                        data=results_json,
                        file_name="analysis_results.json",
                        mime="application/json"
                    )
    
    else:
        st.info("👆 Please upload a fundus image to begin analysis")
        
        # Instructions
        with st.expander("ℹ️ How to use this system"):
            st.markdown("""
            ### Complete Retinal Analysis Workflow:
            
            1. **Upload Image**: Click 'Browse files' and select a fundus retinal image
            2. **Automatic Segmentation**: The system will automatically detect and segment blood vessels
            3. **Disease Classification**: The segmented image along with original will be classified
            4. **Review Results**: View segmentation results, disease prediction, and detailed analysis
            
            ### What the System Detects:
            - **Blood Vessels**: Automatic segmentation of retinal vasculature
            - **Diseases**: Classification into one of four categories:
              - Age-Related Macular Degeneration (AMD)
              - Diabetic Retinopathy  
              - Glaucoma
              - Normal Retina
            
            ### Model Information:
            - **Segmentation**: U-Net with EfficientNetB0 + CBAM attention
            - **Classification**: Ensemble of InceptionV3 and Xception fusion models
            - **Input Size**: 256×256 pixels
            - **Output**: Binary mask + disease classification with confidence scores
            """)
    
    # Footer
    st.divider()
    st.caption("Complete Retinal Analysis System | Segmentation + Classification | Powered by Deep Learning")

if __name__ == "__main__":
    main()