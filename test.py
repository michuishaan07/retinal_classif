import tensorflow as tf
import numpy as np
import os
import time
from PIL import Image
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json

# ============================================================
# 1. SETTINGS & MODEL CONFIGURATION
# ============================================================
IMG_HEIGHT, IMG_WIDTH = 256, 256
LABEL_NAMES = ['AMD', 'Diabetic Retinopathy', 'Glaucoma', 'Normal']  # Fixed to match TFRecord label order

# Paths to the BEST saved models (Local paths)
MODEL_PATHS = [
    '/home/ishaan/Desktop/SEM-7/Project/csvfiles/final_models/best_inceptionv3_fusion.keras',
    '/home/ishaan/Desktop/SEM-7/Project/csvfiles/final_models/best_xception_fusion.keras',
    #'./best_cross_fusion_xcept_inc.keras',
    #'./best_xception_fusion.keras',
]

# Names corresponding to the models
MODEL_NAMES = [
    'IncV3_Fusion', 
    #'Cross_IncV3_Xcept', 
    #'Cross_Xcept_IncV3', 
    'Xcept_Fusion'
]

# Image directory structure
FUNDUS_DIR = './Retina_Images/Fundus'
SEGMENTED_DIR = './Retina_Images/Segmented'

# Global variable to store models, loaded only once
LOADED_MODELS = [] 

def load_all_models():
    """Loads all ensemble models once."""
    global LOADED_MODELS
    if not LOADED_MODELS:
        print(f"⏳ Loading {len(MODEL_PATHS)} ensemble models...")
        for path in MODEL_PATHS:
            if not os.path.exists(path):
                print(f"⚠️  Model not found: {path}")
                continue
            try:
                model = tf.keras.models.load_model(path, compile=False)
                LOADED_MODELS.append(model)
                print(f"   ✓ Loaded: {os.path.basename(path)}")
            except Exception as e:
                print(f"❌ Failed to load {os.path.basename(path)}: {e}")
                
        if len(LOADED_MODELS) == 0:
            raise RuntimeError("Failed to load any ensemble models.")
        print(f"✅ All {len(LOADED_MODELS)} models loaded successfully.\n")
    return LOADED_MODELS

def preprocess_image_pair(fundus_path, segmented_path):
    """Loads, resizes, converts, and prepares a single image pair for batching."""
    
    fundus_img = Image.open(fundus_path).convert('RGB').resize((IMG_WIDTH, IMG_HEIGHT))
    seg_img = Image.open(segmented_path).convert('RGB').resize((IMG_WIDTH, IMG_HEIGHT))

    fundus_arr = np.array(fundus_img, dtype=np.float32)
    seg_arr = np.array(seg_img, dtype=np.float32)

    # Add the batch dimension (1 image)
    fundus_batch = np.expand_dims(fundus_arr, axis=0)
    seg_batch = np.expand_dims(seg_arr, axis=0)
    
    return [fundus_batch, seg_batch]

def extract_label_from_filename(filename):
    """
    Extract label from filename.
    Expected format: XXX_Y.ext where Y is label code
    A = AMD, G = Glaucoma, D = Diabetic Retinopathy, N = Normal
    """
    label_map = {
        'A': 'AMD',
        'G': 'Glaucoma',
        'D': 'Diabetic Retinopathy',
        'N': 'Normal'
    }
    
    try:
        # Extract label from filename (e.g., 713_G.PNG -> G)
        base_name = os.path.splitext(filename)[0]  # Remove extension
        label_code = base_name.split('_')[-1]  # Get last part after underscore
        return label_map.get(label_code.upper(), None)
    except:
        return None

def get_image_pairs(fundus_dir, segmented_dir):
    """
    Scans directories and returns list of (fundus_path, segmented_path, true_label, filename)
    """
    image_pairs = []
    
    fundus_files = set(os.listdir(fundus_dir))
    segmented_files = set(os.listdir(segmented_dir))
    
    # Find matching pairs
    common_files = fundus_files.intersection(segmented_files)
    
    print(f"📁 Found {len(common_files)} matching image pairs")
    
    for filename in sorted(common_files):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            fundus_path = os.path.join(fundus_dir, filename)
            segmented_path = os.path.join(segmented_dir, filename)
            
            true_label = extract_label_from_filename(filename)
            
            if true_label:
                image_pairs.append({
                    'fundus_path': fundus_path,
                    'segmented_path': segmented_path,
                    'true_label': true_label,
                    'filename': filename
                })
            else:
                print(f"⚠️  Skipping {filename}: Could not extract label")
    
    return image_pairs

def classify_image_pair(fundus_path, segmented_path):
    """
    Performs ensemble classification on a single image pair.
    Returns: (final_label, final_confidence, inference_time, list_of_individual_results)
    """
    start_time = time.time()
    
    models = load_all_models()
    
    try:
        input_data = preprocess_image_pair(fundus_path, segmented_path)
    except Exception as e:
        return f"Preprocessing Error: {e}", 0.0, 0.0, []

    all_predictions = []
    individual_results = []
    
    # Predict with All Models Sequentially
    for i, model in enumerate(models):
        pred = model.predict(input_data, verbose=0)[0]
        all_predictions.append(pred)
        
        pred_index = np.argmax(pred)
        individual_results.append({
            'model': MODEL_NAMES[i],
            'label': LABEL_NAMES[pred_index],
            'confidence': float(pred[pred_index]),
            'raw_probs': pred.tolist()
        })
        
    # Ensemble (Average the predictions)
    ensemble_pred = np.mean(np.stack(all_predictions, axis=0), axis=0)
    
    # Get Final Ensemble Result
    predicted_class_index = np.argmax(ensemble_pred)
    predicted_label = LABEL_NAMES[predicted_class_index]
    confidence = float(ensemble_pred[predicted_class_index])
    
    end_time = time.time()
    inference_time = end_time - start_time
    
    return predicted_label, confidence, inference_time, individual_results

def run_inference_on_all_images():
    """
    Runs inference on all image pairs and computes accuracy metrics.
    """
    print("\n" + "="*70)
    print("🔬 ENSEMBLE MODEL EVALUATION ON LOCAL DATASET")
    print("="*70)
    
    # Load models once
    load_all_models()
    
    # Get all image pairs
    image_pairs = get_image_pairs(FUNDUS_DIR, SEGMENTED_DIR)
    
    if len(image_pairs) == 0:
        print("❌ No valid image pairs found. Please check your directory structure.")
        return
    
    print(f"\n🎯 Processing {len(image_pairs)} images...\n")
    
    # Store results
    results = []
    true_labels = []
    predicted_labels = []
    
    # Progress tracking
    total_inference_time = 0
    
    for idx, pair in enumerate(image_pairs, 1):
        print(f"[{idx}/{len(image_pairs)}] Processing: {pair['filename']}", end=" ... ")
        
        label, confidence, duration, individual_results = classify_image_pair(
            pair['fundus_path'], 
            pair['segmented_path']
        )
        
        total_inference_time += duration
        
        # Store results
        true_labels.append(pair['true_label'])
        predicted_labels.append(label)
        
        correct = "✓" if label == pair['true_label'] else "✗"
        print(f"{correct} Predicted: {label} (Conf: {confidence:.3f}) | True: {pair['true_label']}")
        
        results.append({
            'filename': pair['filename'],
            'true_label': pair['true_label'],
            'predicted_label': label,
            'confidence': confidence,
            'inference_time_ms': duration * 1000,
            'correct': label == pair['true_label'],
            'individual_predictions': individual_results
        })
    
    # Calculate metrics
    print("\n" + "="*70)
    print("📊 EVALUATION METRICS")
    print("="*70)
    
    accuracy = accuracy_score(true_labels, predicted_labels)
    print(f"\n🎯 **Overall Ensemble Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)**")
    print(f"⏱️  **Average Inference Time: {(total_inference_time/len(image_pairs))*1000:.2f} ms per image**")
    print(f"⏱️  **Total Processing Time: {total_inference_time:.2f} seconds**")
    
    # Per-class accuracy
    print("\n📈 Per-Class Accuracy:")
    for label in LABEL_NAMES:
        label_indices = [i for i, tl in enumerate(true_labels) if tl == label]
        if label_indices:
            label_accuracy = accuracy_score(
                [true_labels[i] for i in label_indices],
                [predicted_labels[i] for i in label_indices]
            )
            print(f"   {label:25s}: {label_accuracy:.4f} ({label_accuracy*100:.2f}%)")
    
    # Classification report
    print("\n📋 Detailed Classification Report:")
    print(classification_report(true_labels, predicted_labels, target_names=LABEL_NAMES))
    
    # Confusion Matrix
    print("\n🔢 Confusion Matrix:")
    cm = confusion_matrix(true_labels, predicted_labels, labels=LABEL_NAMES)
    print("\n         Predicted →")
    print(f"         {' | '.join([f'{l[:10]:^10}' for l in LABEL_NAMES])}")
    print("         " + "-"*50)
    for i, label in enumerate(LABEL_NAMES):
        print(f"True {label[:10]:10s} | {' | '.join([f'{cm[i][j]:^10}' for j in range(len(LABEL_NAMES))])}")
    
    # Individual model performance
    print("\n" + "="*70)
    print("🤖 INDIVIDUAL MODEL PERFORMANCE")
    print("="*70)
    
    for model_idx, model_name in enumerate(MODEL_NAMES):
        model_predictions = [r['individual_predictions'][model_idx]['label'] for r in results]
        model_accuracy = accuracy_score(true_labels, model_predictions)
        print(f"{model_name:25s}: {model_accuracy:.4f} ({model_accuracy*100:.2f}%)")
    
    # Save results to file
    print("\n💾 Saving results...")
    
    # Save detailed results as JSON
    with open('inference_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("   ✓ Detailed results saved to: inference_results.json")
    
    # Save summary as CSV
    df = pd.DataFrame([{
        'filename': r['filename'],
        'true_label': r['true_label'],
        'predicted_label': r['predicted_label'],
        'confidence': r['confidence'],
        'correct': r['correct']
    } for r in results])
    df.to_csv('inference_summary.csv', index=False)
    print("   ✓ Summary saved to: inference_summary.csv")
    
    print("\n" + "="*70)
    print("✅ Evaluation Complete!")
    print("="*70)

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    try:
        run_inference_on_all_images()
    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()