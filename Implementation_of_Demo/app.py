from __future__ import annotations

import json
import traceback
import glob
import sys
import base64
import io
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

from flask import Flask, render_template, request, jsonify, send_from_directory, Response
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from werkzeug.utils import secure_filename

# TensorFlow / Keras imports
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

# Computer Vision imports
import cv2
from skimage import filters, feature, segmentation
from skimage.morphology import opening, closing, disk

# ✅ Legacy-safe Keras model loader (for old .h5 files)
try:
    from keras.src.legacy.saving import legacy_h5_format

    def safe_load_model(path):
        print("📦 Using legacy Keras loader for .h5 model")
        return legacy_h5_format.load_model_from_hdf5(path, compile=False)

except Exception:
    from tensorflow.keras.models import load_model

    def safe_load_model(path):
        print("📦 Using standard Keras loader")
        return load_model(path, compile=False)


# ----------------- CONFIG / PATHS -----------------
BASE_DIR = Path(r"C:\Users\Bhargav M\Web\SCEAI")
UPLOAD_DIR = BASE_DIR / "uploads"
PREPROCESSED_DIR = BASE_DIR / "preprocessed"
PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_MODEL_PATHS: List[str] = [
    str(BASE_DIR / "training" / "models" / "plant_disease_model.h5"),
    str(BASE_DIR / "training" / "models" / "mobilenetv2_model_10_epochs.h5"),
    str(BASE_DIR / "training" / "models" / "mobilenetv2_best.h5"),
    str(BASE_DIR / "training" / "plant_disease_model.h5"),
    str(BASE_DIR / "plant_disease_model.h5"),
    str(BASE_DIR / "training" / "*.h5"),
    str(BASE_DIR / "*.h5"),
]

CLASS_JSON_PATH = str(BASE_DIR / "training" / "models" / "classes.json")
FALLBACK_CLASS_NAMES: List[str] = [
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight',
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot', 'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus', 'Tomato_healthy'
]

ALLOWED_EXTS = {'png', 'jpg', 'jpeg', 'bmp'}
CONFIDENCE_THRESHOLD = 0.40

# ----------------- APP INIT -----------------
app = Flask(__name__, static_folder='static')
app.config['UPLOAD_FOLDER'] = str(UPLOAD_DIR)
app.config['PREPROCESSED_FOLDER'] = str(PREPROCESSED_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ----------------- GLOBALS -----------------
model: Optional[object] = None
MODEL_PATH: Optional[str] = None
CLASS_NAMES: List[str] = []
CURRENT_PREPROCESSING_RESULTS: Dict[str, Any] = {}

# ----------------- ENHANCED PREPROCESSING PIPELINE -----------------

class PlantImagePreprocessor:
    """Enhanced preprocessing pipeline for plant disease images"""
    
    def __init__(self):
        self.gabor_filters = self._create_gabor_filters()
    
    def _create_gabor_filters(self) -> List[np.ndarray]:
        """Create Gabor filters for texture analysis"""
        filters = []
        ksize = 31
        for theta in np.arange(0, np.pi, np.pi / 8):  # 8 orientations
            for freq in [0.1, 0.3, 0.5, 0.7]:  # 4 frequencies
                kern = cv2.getGaborKernel((ksize, ksize), freq, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
                filters.append(kern)
        return filters
    
    def extract_gabor_features(self, image: np.ndarray) -> np.ndarray:
        """Extract Gabor features and create attention maps"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        gabor_responses = []
        for kern in self.gabor_filters:
            filtered = cv2.filter2D(gray, cv2.CV_32F, kern)
            gabor_responses.append(filtered)
        
        # Create attention map by combining responses
        attention_map = np.mean(gabor_responses, axis=0)
        attention_map = cv2.normalize(attention_map, None, 0, 255, cv2.NORM_MINMAX)
        
        # Apply colormap for better visualization
        attention_colored = cv2.applyColorMap(attention_map.astype(np.uint8), cv2.COLORMAP_JET)
        
        return attention_colored
    
    def enhanced_otsu_segmentation(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Improved OSTU + Bayesian segmentation for leaf extraction"""
        
        # Convert to appropriate color space
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            a_channel = lab[:,:,1]
        else:
            a_channel = image
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(a_channel, (5, 5), 0)
        
        # OSTU thresholding
        _, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Bayesian refinement using adaptive thresholding
        adaptive_thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Combine both methods
        combined_mask = cv2.bitwise_and(otsu_mask, adaptive_thresh)
        
        # Clean up the mask
        cleaned_mask = self._remove_small_objects(combined_mask, min_size=500)
        
        # Create visualization with original image and mask overlay
        if len(image.shape) == 3:
            mask_visualization = image.copy()
            mask_visualization[cleaned_mask == 255] = [0, 255, 0]  # Green overlay
        else:
            mask_visualization = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            mask_visualization[cleaned_mask == 255] = [0, 255, 0]
        
        return cleaned_mask, mask_visualization
    
    def _remove_small_objects(self, mask: np.ndarray, min_size: int = 500) -> np.ndarray:
        """Remove small noisy components from mask"""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        cleaned = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_size:
                cleaned[labels == i] = 255
        
        return cleaned
    
    def advanced_background_removal(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Advanced background removal using GrabCut refinement"""
        
        # Initial mask from segmentation
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        # Convert mask for GrabCut (0: bg, 1: fg, 2: probable bg, 3: probable fg)
        grabcut_mask = np.where(mask == 255, 3, 0).astype(np.uint8)
        
        # Apply GrabCut
        try:
            cv2.grabCut(image, grabcut_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        except:
            # Fallback to original mask if GrabCut fails
            final_mask = mask
        else:
            # Create final mask
            final_mask = np.where((grabcut_mask == 2) | (grabcut_mask == 0), 0, 1).astype('uint8') * 255
        
        # Apply mask to image
        result = cv2.bitwise_and(image, image, mask=final_mask)
        
        # Create before/after visualization
        before_after = np.hstack([image, result])
        
        return result, before_after
    
    def enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        """Image enhancement for better feature extraction"""
        
        # Contrast enhancement using CLAHE
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(lab[:,:,0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(image)
        
        # Sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        # Noise reduction
        denoised = cv2.medianBlur(sharpened, 3)
        
        # Create enhancement visualization
        if len(image.shape) == 3:
            original_resized = cv2.resize(image, (300, 300))
            enhanced_resized = cv2.resize(denoised, (300, 300))
            enhancement_visual = np.hstack([original_resized, enhanced_resized])
        else:
            enhancement_visual = denoised
        
        return denoised, enhancement_visual
    
    def full_preprocessing_pipeline(self, image_path: str) -> Dict[str, Any]:
        """Complete preprocessing pipeline with visualizations"""
        
        # Load original image
        original = cv2.imread(image_path)
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        
        results = {
            'original': original,
            'visualizations': {},
            'processed_images': {}
        }
        
        # Step 1: Gabor Features and Attention Maps
        print("🔍 Step 1: Extracting Gabor features...")
        attention_map = self.extract_gabor_features(original)
        results['visualizations']['gabor_attention'] = attention_map
        results['processed_images']['attention_map'] = attention_map
        
        # Step 2: OSTU + Bayes Segmentation
        print("🔍 Step 2: Performing segmentation...")
        segmentation_mask, segmentation_visual = self.enhanced_otsu_segmentation(original)
        results['visualizations']['segmentation'] = segmentation_visual
        results['processed_images']['segmentation_mask'] = segmentation_mask
        
        # Step 3: Background Removal
        print("🔍 Step 3: Removing background...")
        background_removed, bg_removal_visual = self.advanced_background_removal(original, segmentation_mask)
        results['visualizations']['background_removal'] = bg_removal_visual
        results['processed_images']['background_removed'] = background_removed
        
        # Step 4: Image Enhancement
        print("🔍 Step 4: Enhancing image...")
        enhanced_image, enhancement_visual = self.enhance_image_quality(background_removed)
        results['visualizations']['enhancement'] = enhancement_visual
        results['processed_images']['enhanced_final'] = enhanced_image
        
        # Save all visualizations
        filename = Path(image_path).stem
        results['processed_paths'] = {}
        
        for step_name, img in results['visualizations'].items():
            save_path = PREPROCESSED_DIR / f"{filename}_{step_name}.png"
            if len(img.shape) == 2:  # Grayscale
                cv2.imwrite(str(save_path), img)
            else:  # Color
                cv2.imwrite(str(save_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            results['processed_paths'][step_name] = f"/preprocessed/{save_path.name}"
        
        print("✅ Preprocessing pipeline completed successfully")
        return results

# Initialize preprocessor
preprocessor = PlantImagePreprocessor()

# ----------------- UTIL: LOAD CLASS NAMES -----------------
def load_class_names() -> None:
    global CLASS_NAMES
    if Path(CLASS_JSON_PATH).is_file():
        try:
            with open(CLASS_JSON_PATH, 'r', encoding='utf-8') as fh:
                cls = json.load(fh)
            if isinstance(cls, list) and len(cls) > 0:
                print("✅ Loaded class names from classes.json")
                CLASS_NAMES = cls
                return
        except Exception as e:
            print("⚠️ Failed loading classes.json:", e)
    CLASS_NAMES = FALLBACK_CLASS_NAMES
    print("ℹ️ Using fallback class names list (make sure order matches training)")

# ----------------- UTIL: FIND MODEL PATH -----------------
def find_model_path() -> Optional[str]:
    for p in SEARCH_MODEL_PATHS:
        if '*' in p:
            for f in glob.glob(p):
                if f.endswith('.h5'):
                    return str(Path(f).resolve())
        else:
            if Path(p).exists():
                return str(Path(p).resolve())
    return None

# ----------------- LOAD MODEL -----------------
def load_plant_model() -> bool:
    global model, MODEL_PATH
    try:
        MODEL_PATH = find_model_path()
        if MODEL_PATH is None:
            print("❌ No .h5 model found in expected locations. Put your model in training/models or project root.")
            return False

        print(f"🔄 Loading model from: {MODEL_PATH}")
        model = safe_load_model(MODEL_PATH)

        try:
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        except Exception:
            pass

        print("✅ Model loaded. Input shape:", model.input_shape, "Output shape:", model.output_shape)
        return True
    except Exception as e:
        print("❌ Error loading model:", e)
        traceback.print_exc()
        return False

# ----------------- ENHANCED PREPROCESSING -----------------
def resize_to_model(img: Image.Image) -> tuple[int, int]:
    try:
        inp_shape = model.input_shape
        if inp_shape is None:
            size = (224, 224)
        else:
            if len(inp_shape) == 4:
                h, w = inp_shape[1], inp_shape[2]
                if h is None or w is None:
                    size = (224, 224)
                else:
                    size = (w, h)
            else:
                size = (224, 224)
    except Exception:
        size = (224, 224)
    return size

def preprocess_mode_standard(img_path: str, size: tuple[int, int]):
    img = Image.open(img_path).convert('RGB').resize(size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def preprocess_mode_mobilenet(img_path: str, size: tuple[int, int]):
    img = Image.open(img_path).convert('RGB').resize(size)
    arr = np.array(img, dtype=np.float32)
    arr = mobilenet_preprocess(arr)
    return np.expand_dims(arr, axis=0)

def preprocess_mode_enhanced(img_path: str, size: tuple[int, int]):
    """Enhanced preprocessing using the full pipeline"""
    # Run full preprocessing pipeline
    preprocessing_results = preprocessor.full_preprocessing_pipeline(img_path)
    
    # Use the enhanced final image
    enhanced_img = preprocessing_results['processed_images']['enhanced_final']
    
    # Resize to model input size
    enhanced_img = cv2.resize(enhanced_img, size)
    
    # Normalize
    arr = enhanced_img.astype(np.float32) / 255.0
    return np.expand_dims(arr, axis=0), preprocessing_results

# ----------------- ENHANCED PREDICTION HELPER -----------------
def predict_best(img_path: str) -> Tuple[str, np.ndarray, Dict[str, Any]]:
    size = resize_to_model(Image.open(img_path))
    preprocessing_results = {}
    
    candidates = []
    
    # Try enhanced preprocessing first
    try:
        x_enhanced, preproc_results = preprocess_mode_enhanced(img_path, size)
        preprocessing_results = preproc_results
        preds_enhanced = model.predict(x_enhanced, verbose=0)[0]
        candidates.append(("enhanced", preds_enhanced))
        print("✅ Enhanced preprocessing completed successfully")
    except Exception as e:
        print("⚠️ Enhanced preprocess failed:", e)
        traceback.print_exc()
    
    # Fallback to standard methods
    try:
        x_std = preprocess_mode_standard(img_path, size)
        preds_std = model.predict(x_std, verbose=0)[0]
        candidates.append(("standard", preds_std))
    except Exception as e:
        print("⚠️ standard preprocess failed:", e)

    try:
        x_mob = preprocess_mode_mobilenet(img_path, size)
        preds_mob = model.predict(x_mob, verbose=0)[0]
        candidates.append(("mobilenet", preds_mob))
    except Exception as e:
        print("⚠️ mobilenet preprocess failed:", e)

    if not candidates:
        raise RuntimeError("No preprocess mode worked")

    chosen_mode, probs = max(candidates, key=lambda t: np.max(t[1]))
    return chosen_mode, probs, preprocessing_results

# ----------------- IMAGE UTILS -----------------
def numpy_to_base64(image_array: np.ndarray) -> str:
    """Convert numpy array to base64 string for frontend display"""
    if len(image_array.shape) == 2:
        image = Image.fromarray(image_array.astype('uint8'), 'L')
    else:
        image = Image.fromarray(image_array.astype('uint8'), 'RGB')
    
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    buffer.seek(0)
    
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{image_base64}"

# ----------------- HELPERS -----------------
def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTS

def top_k_from_probs(probs: np.ndarray, k: int = 3) -> List[Tuple[int, float]]:
    idxs = np.argsort(probs)[-k:][::-1]
    return [(int(idx), float(probs[idx])) for idx in idxs]

def safe_class_name(idx: int) -> str:
    if 0 <= idx < len(CLASS_NAMES):
        return CLASS_NAMES[idx]
    return f"class_{idx}"

# ----------------- ENHANCED ROUTES -----------------
@app.route('/')
def home():
    template_path = Path('templates/index.html')
    if template_path.exists():
        return render_template('index.html')
    return "Upload page not found. Use /predict endpoint."

@app.route('/predict', methods=['POST'])
def predict():
    global CURRENT_PREPROCESSING_RESULTS
    
    if model is None:
        return jsonify({'error': 'Model not loaded on server'}), 500
    if 'file' not in request.files:
        return jsonify({'error': 'no file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'no file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'invalid file type'}), 400

    filename = secure_filename(file.filename)
    save_path = Path(app.config['UPLOAD_FOLDER']) / filename
    file.save(str(save_path))

    try:
        img_info = Image.open(str(save_path))
        img_size = img_info.size
        img_mode = img_info.mode
        print(f"DEBUG IMAGE SAVED: filename={filename}, size={img_size}, mode={img_mode}, path={save_path}")
        img_info.close()
    except Exception as e:
        print("⚠️ Could not read saved image for diagnostics:", e)

    try:
        mode, probs, preprocessing_results = predict_best(str(save_path))
        CURRENT_PREPROCESSING_RESULTS = preprocessing_results
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'prediction failed: {str(e)}'}), 500

    top = top_k_from_probs(probs, k=3)
    top_list = []
    for idx, p in top:
        name = safe_class_name(idx)
        top_list.append({'index': idx, 'class': name, 'confidence': round(float(p) * 100, 2)})

    print("DEBUG RAW PROBS:", [float(p) for p in probs])
    print("DEBUG TOP PREDICTIONS:", top_list)

    top0_conf = float(top_list[0]['confidence']) / 100.0
    uncertain = top0_conf < CONFIDENCE_THRESHOLD

    # Create base64 previews for frontend
    preprocessing_previews = {}
    if 'visualizations' in preprocessing_results:
        for step_name, viz_image in preprocessing_results['visualizations'].items():
            preprocessing_previews[step_name] = numpy_to_base64(viz_image)

    response = {
        'success': True,
        'chosen_preprocessing': mode,
        'prediction': top_list[0]['class'],
        'confidence_percent': top_list[0]['confidence'],
        'uncertain': uncertain,
        'top_predictions': top_list,
        'image_url': f"/uploads/{filename}",
        'preprocessing_steps': preprocessing_results.get('processed_paths', {}),
        'preprocessing_previews': preprocessing_previews  # Base64 images for immediate display
    }

    print("---- Prediction debug ----")
    print("File:", str(save_path))
    print("Chosen preprocessing:", mode)
    print("Preprocessing steps available:", list(preprocessing_results.get('processed_paths', {}).keys()))
    for i, p in enumerate(probs):
        cname = safe_class_name(i)
        print(f" {i:02d} {cname:40s} {p:.4f}")
    print("--------------------------")

    return jsonify(response)

@app.route('/preprocessing_visualization/<step_name>')
def get_preprocessing_visualization(step_name):
    """Get specific preprocessing step visualization"""
    if step_name in CURRENT_PREPROCESSING_RESULTS.get('visualizations', {}):
        viz_image = CURRENT_PREPROCESSING_RESULTS['visualizations'][step_name]
        img_pil = Image.fromarray(viz_image.astype('uint8'))
        
        buffer = io.BytesIO()
        img_pil.save(buffer, format='PNG')
        buffer.seek(0)
        
        return Response(buffer.getvalue(), mimetype='image/png')
    else:
        return jsonify({'error': 'Visualization not found'}), 404

@app.route('/preprocessing_steps')
def get_preprocessing_steps():
    """Get all available preprocessing steps with descriptions"""
    steps = {
        'gabor_attention': {
            'name': 'Gabor Features & Attention Maps',
            'description': 'Texture analysis using Gabor filters to create attention maps highlighting important regions',
            'endpoint': '/preprocessing_visualization/gabor_attention'
        },
        'segmentation': {
            'name': 'OSTU + Bayes Segmentation', 
            'description': 'Leaf extraction using combined OSTU thresholding and Bayesian segmentation',
            'endpoint': '/preprocessing_visualization/segmentation'
        },
        'background_removal': {
            'name': 'Background Removal',
            'description': 'Advanced background removal using GrabCut algorithm',
            'endpoint': '/preprocessing_visualization/background_removal'
        },
        'enhancement': {
            'name': 'Image Enhancement',
            'description': 'Quality enhancement using CLAHE, sharpening and noise reduction',
            'endpoint': '/preprocessing_visualization/enhancement'
        }
    }
    return jsonify(steps)

@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/preprocessed/<path:filename>')
def serve_preprocessed(filename):
    return send_from_directory(app.config['PREPROCESSED_FOLDER'], filename)

@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_path': MODEL_PATH,
        'preprocessing_available': True
    })

# ----------------- START -----------------
if __name__ == "__main__":
    load_class_names()
    ok = load_plant_model()
    if not ok:
        print("🔴 Model failed to load — put a .h5 in training/models or project root.")
        sys.exit(1)
    else:
        print("🟢 Model loaded and ready.")
        print("🔄 Enhanced preprocessing pipeline initialized")
    
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)