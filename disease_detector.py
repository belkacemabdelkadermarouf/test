"""
Plant Disease Detection Model - Your trained model
"""

import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

class PlantDiseaseDetector:
    def __init__(self, model_path: str):
        """Initialize the disease detection model"""
        print(f"🌿 Loading disease detection model from {model_path}...")
        
        if not os.path.exists(model_path):
            print(f"⚠️ Model not found at {model_path}")
            self.model = None
        else:
            self.model = tf.keras.models.load_model(model_path)
            print("✅ Disease detector ready!")
        
        # 38 PlantVillage classes
        self.class_names = [
            'Apple scab', 'Apple black rot', 'Apple cedar rust', 'Apple healthy',
            'Blueberry healthy', 'Cherry powdery mildew', 'Cherry healthy',
            'Corn leaf spot', 'Corn rust', 'Corn blight', 'Corn healthy',
            'Grape black rot', 'Grape esca', 'Grape leaf blight', 'Grape healthy',
            'Orange greening', 'Peach bacterial spot', 'Peach healthy',
            'Pepper bacterial spot', 'Pepper healthy', 'Potato early blight',
            'Potato late blight', 'Potato healthy', 'Raspberry healthy',
            'Soybean healthy', 'Squash powdery mildew', 'Strawberry leaf scorch',
            'Strawberry healthy', 'Tomato bacterial spot', 'Tomato early blight',
            'Tomato late blight', 'Tomato leaf mold', 'Tomato septoria spot',
            'Tomato spider mites', 'Tomato target spot', 'Tomato yellow curl',
            'Tomato mosaic virus', 'Tomato healthy'
        ]
        
        self.confidence_threshold = 0.7
    
    def predict(self, image_path: str) -> dict:
        """Predict disease from image"""
        if self.model is None:
            return {
                'status': 'error',
                'message': 'Model not loaded. Please check model path.'
            }
        
        try:
            img = image.load_img(image_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0
            
            predictions = self.model.predict(img_array, verbose=0)[0]
            predicted_idx = np.argmax(predictions)
            confidence = float(predictions[predicted_idx])
            
            if confidence < self.confidence_threshold:
                return {
                    'status': 'low_confidence',
                    'disease': None,
                    'confidence': confidence,
                    'message': "Confidence too low. Please take a clearer photo."
                }
            
            disease_name = self.class_names[predicted_idx]
            crop = disease_name.split()[0] if disease_name else "Unknown"
            
            return {
                'status': 'identified',
                'disease': disease_name,
                'confidence': confidence,
                'crop': crop,
                'treatment': self._get_treatment(disease_name)
            }
        
        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }
    
    def _get_treatment(self, disease_name: str) -> str:
        """Get treatment recommendation"""
        disease_lower = disease_name.lower()
        
        if 'late blight' in disease_lower:
            return "Apply copper-based fungicides. Remove infected leaves. Ensure good air circulation."
        elif 'early blight' in disease_lower:
            return "Use chlorothalonil or mancozeb. Practice crop rotation."
        elif 'bacterial spot' in disease_lower:
            return "Apply copper bactericides. Remove infected plants. Avoid overhead watering."
        elif 'leaf mold' in disease_lower:
            return "Improve air circulation. Reduce humidity. Remove affected leaves."
        elif 'rust' in disease_lower:
            return "Apply fungicide. Remove infected leaves. Use resistant varieties."
        elif 'healthy' in disease_lower:
            return "Your plant appears healthy! Continue regular care and monitoring."
        else:
            return "Consult local agricultural expert for treatment recommendations."