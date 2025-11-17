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

# Set page config
st.set_page_config(
    page_title="Fundus Image Segmentation",
    page_icon="👁️",
    layout="wide"
)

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

# Load model with caching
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

def preprocess_image(image, target_size=(256, 256)):
    """Preprocess image exactly as done during training"""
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

# Streamlit UI
st.title("👁️ Fundus Image Segmentation")
st.markdown("### Upload a fundus image to segment blood vessels")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    model_path = st.text_input(
        "Model Path", 
        value="/home/ishaan/Desktop/SEM-7/Project/csvfiles/final_models/segmentation.keras",
        help="Path to your trained model file"
    )
    
    load_method = st.radio(
        "Load Method",
        options=['direct', 'weights'],
        index=0,
        help="Direct: Load entire model | Weights: Rebuild architecture and load weights"
    )
    
    threshold = st.slider(
        "Segmentation Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Threshold for binary segmentation"
    )
    
    show_overlay = st.checkbox("Show Overlay", value=True)
    overlay_alpha = st.slider("Overlay Transparency", 0.0, 1.0, 0.5, 0.05)

# Main content
try:
    model = load_segmentation_model(model_path, load_method)
    st.success("✅ Model loaded successfully!")
    st.info(f"Model input shape: {model.input_shape}")
except Exception as e:
    st.error(f"❌ Error loading model: {str(e)}")
    st.info("Please ensure the model path is correct and the model file exists.")
    st.stop()

# File uploader
uploaded_file = st.file_uploader(
    "Choose a fundus image...",
    type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
    help="Upload a fundus retinal image"
)

if uploaded_file is not None:
    # Load and display original image
    original_image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Original Image")
        st.image(original_image, use_container_width=True)
    
    # Process button
    if st.button("🔍 Segment Image", type="primary"):
        with st.spinner("Processing image..."):
            # Preprocess
            preprocessed = preprocess_image(original_image)
            
            # Predict
            prediction = model.predict(preprocessed, verbose=0)
            mask = prediction[0, :, :, 0]
            
            # Apply threshold
            binary_mask = (mask > threshold).astype(np.float32)
            
            # Display results
            with col2:
                st.subheader("Segmentation Mask")
                st.image(binary_mask, use_container_width=True, clamp=True)
            
            with col3:
                st.subheader("Overlay")
                if show_overlay:
                    overlay = create_overlay(original_image, binary_mask, overlay_alpha)
                    st.image(overlay, use_container_width=True)
                else:
                    st.info("Enable 'Show Overlay' in settings")
            
            # Metrics
            st.divider()
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            
            with metric_col1:
                vessel_percentage = np.sum(binary_mask) / (256 * 256) * 100
                st.metric("Vessel Coverage", f"{vessel_percentage:.2f}%")
            
            with metric_col2:
                mean_confidence = np.mean(mask)
                st.metric("Mean Confidence", f"{mean_confidence:.3f}")
            
            with metric_col3:
                max_confidence = np.max(mask)
                st.metric("Max Confidence", f"{max_confidence:.3f}")
            
            # Download buttons
            st.divider()
            download_col1, download_col2 = st.columns(2)
            
            with download_col1:
                # Convert mask to image
                mask_image = Image.fromarray((binary_mask * 255).astype(np.uint8))
                mask_bytes = np.array(mask_image).tobytes()
                st.download_button(
                    label="⬇️ Download Mask",
                    data=mask_bytes,
                    file_name="segmentation_mask.png",
                    mime="image/png"
                )
            
            with download_col2:
                if show_overlay:
                    overlay_image = Image.fromarray(overlay.astype(np.uint8))
                    overlay_bytes = np.array(overlay_image).tobytes()
                    st.download_button(
                        label="⬇️ Download Overlay",
                        data=overlay_bytes,
                        file_name="overlay.png",
                        mime="image/png"
                    )

else:
    st.info("👆 Please upload a fundus image to begin segmentation")
    
    # Example section
    with st.expander("ℹ️ How to use"):
        st.markdown("""
        1. **Upload Image**: Click on 'Browse files' and select a fundus image
        2. **Adjust Settings**: Use the sidebar to modify threshold and overlay settings
        3. **Segment**: Click the 'Segment Image' button to process
        4. **Review Results**: View the original, mask, and overlay images
        5. **Download**: Save the segmentation mask and overlay images
        
        **Model Information:**
        - Architecture: U-Net with EfficientNetB0 backbone
        - Attention: CBAM (Convolutional Block Attention Module)
        - Input Size: 256x256 pixels
        - Output: Binary segmentation mask
        """)

# Footer
st.divider()
st.caption("Fundus Image Segmentation | Powered by U-Net + EfficientNetB0 + CBAM")