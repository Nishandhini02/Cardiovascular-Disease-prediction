from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier
from tensorflow import keras
from pytorch_tabnet.tab_model import TabNetClassifier
import torch
import json
import os
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

# Feature names for proper DataFrame creation
feature_names = ['age_years', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 
                 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'bmi']

# Load all models
print("Loading models...")
models_loaded = False
ensemble_weights = None

try:
    scaler = joblib.load('models/scaler.pkl')
    xgb_model = joblib.load('models/xgboost_model.pkl')
    lgb_model = joblib.load('models/lightgbm_model.pkl')
    cat_model = CatBoostClassifier()
    cat_model.load_model('models/catboost_model.cbm')
    mlp_model = joblib.load('models/mlp_model.pkl')
    tabnet_model = TabNetClassifier()
    tabnet_model.load_model('models/tabnet_model.zip')
    dnn_model = keras.models.load_model('models/dnn_model.h5')
    cnn_lstm_model = keras.models.load_model('models/cnn_lstm_model.h5')
    
    # Try to load ensemble models (optional)
    try:
        meta_learner = joblib.load('models/meta_learner.pkl')
        print("✓ Meta-learner loaded")
    except:
        meta_learner = None
        print("⚠ Meta-learner not found")
    
    try:
        stacking_ensemble = joblib.load('models/stacking_ensemble.pkl')
        print("✓ Stacking ensemble loaded")
    except:
        stacking_ensemble = None
        print("⚠ Stacking ensemble not found")
    
    # Try to load weighted ensemble weights (NEW!)
    try:
        ensemble_weights = joblib.load('models/ensemble_weights.pkl')
        print("✓ Weighted ensemble loaded")
        print("  Weights:", ensemble_weights)
    except:
        ensemble_weights = None
        print("⚠ Weighted ensemble weights not found - will use equal weights")
    
    print("\n✅ All base models loaded successfully!")
    models_loaded = True
    
except Exception as e:
    print(f"❌ Error loading models: {e}")
    print("Please run train_cardio_ensemble.py first to generate model files!")

def get_health_advice(features, risk_level, probability):
    """Generate personalized health advice based on patient data"""
    advice = {
        'lifestyle': [],
        'medical': [],
        'diet': [],
        'exercise': [],
        'warning_signs': []
    }
    
    age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active, bmi = features[0]
    
    # BMI Assessment
    if bmi >= 30:
        advice['lifestyle'].append("⚠️ Your BMI indicates obesity. Weight loss of 5-10% can significantly reduce cardiovascular risk.")
        advice['diet'].append("Focus on a calorie-deficit diet with whole foods, vegetables, and lean proteins.")
    elif bmi >= 25:
        advice['lifestyle'].append("⚠️ Your BMI is in the overweight range. Gradual weight loss is recommended.")
        advice['diet'].append("Consider portion control and increase intake of fruits and vegetables.")
    else:
        advice['lifestyle'].append("✓ Your BMI is in a healthy range. Maintain your current weight.")
    
    # Blood Pressure
    if ap_hi >= 140 or ap_lo >= 90:
        advice['medical'].append("🚨 HIGH PRIORITY: Your blood pressure is elevated. Consult a doctor immediately.")
        advice['lifestyle'].append("⚠️ Reduce sodium intake to less than 2,300mg per day (ideally 1,500mg).")
        advice['diet'].append("Follow the DASH diet: rich in fruits, vegetables, whole grains, and low-fat dairy.")
    elif ap_hi >= 130 or ap_lo >= 80:
        advice['medical'].append("⚠️ Your blood pressure is in Stage 1 Hypertension range. Medical consultation recommended.")
        advice['lifestyle'].append("Monitor your blood pressure regularly at home.")
    elif ap_hi >= 120:
        advice['medical'].append("Monitor your blood pressure. You're in the elevated range.")
    else:
        advice['medical'].append("✓ Your blood pressure is in a healthy range.")
    
    # Cholesterol
    if cholesterol == 3:
        advice['medical'].append("🚨 HIGH PRIORITY: Cholesterol is well above normal. Get lipid panel test immediately.")
        advice['diet'].append("Eliminate trans fats, reduce saturated fats, and increase omega-3 fatty acids.")
        advice['diet'].append("Consider adding: fish (salmon, mackerel), nuts, olive oil, oatmeal.")
    elif cholesterol == 2:
        advice['medical'].append("⚠️ Cholesterol is above normal. Schedule a doctor's appointment.")
        advice['diet'].append("Reduce red meat, full-fat dairy, and processed foods.")
    else:
        advice['diet'].append("✓ Maintain your healthy cholesterol levels with a balanced diet.")
    
    # Glucose
    if gluc == 3:
        advice['medical'].append("🚨 HIGH PRIORITY: Glucose is well above normal. Test for diabetes immediately.")
        advice['diet'].append("Limit sugar and refined carbohydrates. Focus on complex carbs and fiber.")
        advice['exercise'].append("Regular physical activity helps regulate blood sugar levels.")
    elif gluc == 2:
        advice['medical'].append("⚠️ Glucose is above normal (pre-diabetes risk). Get HbA1c test.")
        advice['diet'].append("Reduce simple sugars, white bread, and sugary drinks.")
    
    # Smoking
    if smoke == 1:
        advice['lifestyle'].append("🚨 CRITICAL: STOP SMOKING. Smoking doubles your risk of heart disease.")
        advice['medical'].append("Ask your doctor about smoking cessation programs and nicotine replacement therapy.")
        advice['lifestyle'].append("Benefits begin within hours of quitting and continue for years.")
    
    # Alcohol
    if alco == 1:
        advice['lifestyle'].append("⚠️ Limit alcohol consumption. Maximum: 1 drink/day (women), 2 drinks/day (men).")
        advice['lifestyle'].append("Excessive alcohol raises blood pressure and contributes to heart failure.")
    
    # Physical Activity
    if active == 0:
        advice['exercise'].append("🚨 Start exercising! Aim for 150 minutes of moderate aerobic activity per week.")
        advice['exercise'].append("Begin with: 30-minute brisk walks, 5 days a week.")
        advice['exercise'].append("Include strength training at least 2 days per week.")
    else:
        advice['exercise'].append("✓ Great! Continue your regular physical activity.")
        advice['exercise'].append("Mix cardio, strength training, and flexibility exercises.")
    
    # Age-related advice
    if age >= 60:
        advice['medical'].append("Regular cardiovascular screenings recommended for your age group.")
        advice['exercise'].append("Include balance exercises to prevent falls.")
    elif age >= 45:
        advice['medical'].append("Annual cardiovascular risk assessment recommended.")
    
    # Risk-based advice
    if risk_level == "Very High" or probability > 0.75:
        advice['warning_signs'].append("🚨 SEEK IMMEDIATE MEDICAL ATTENTION IF YOU EXPERIENCE:")
        advice['warning_signs'].append("• Chest pain or discomfort")
        advice['warning_signs'].append("• Shortness of breath")
        advice['warning_signs'].append("• Pain in neck, jaw, throat, upper abdomen, or back")
        advice['warning_signs'].append("• Pain, numbness, or weakness in legs/arms")
        advice['warning_signs'].append("• Sudden severe headache or dizziness")
        advice['medical'].append("🚨 Schedule comprehensive cardiovascular evaluation URGENTLY.")
        advice['medical'].append("Consider: ECG, stress test, echocardiogram, and blood tests.")
    elif risk_level == "High" or probability > 0.6:
        advice['medical'].append("⚠️ Schedule a cardiovascular check-up within 1-2 weeks.")
        advice['medical'].append("Discuss preventive medications with your doctor (statins, aspirin).")
    elif risk_level == "Moderate":
        advice['medical'].append("Schedule a routine cardiovascular check-up within 1 month.")
        advice['lifestyle'].append("Focus on lifestyle modifications to reduce risk.")
    else:
        advice['medical'].append("✓ Maintain regular check-ups (annually).")
        advice['lifestyle'].append("Continue healthy habits to keep your risk low.")
    
    # General recommendations
    advice['diet'].append("General: Mediterranean diet is proven to reduce cardiovascular disease.")
    advice['diet'].append("Increase: Whole grains, fruits, vegetables, fish, nuts, legumes.")
    advice['diet'].append("Decrease: Red meat, processed foods, added sugars, saturated fats.")
    
    advice['lifestyle'].append("Stress management: Practice meditation, yoga, or deep breathing exercises.")
    advice['lifestyle'].append("Sleep: Aim for 7-9 hours of quality sleep per night.")
    advice['lifestyle'].append("Regular monitoring: Track blood pressure, weight, and symptoms.")
    
    return advice

def get_bmi_category(bmi):
    """Get BMI category"""
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not models_loaded:
        return render_template('error.html', error="Models not loaded. Please run train_cardio_ensemble.py first.")
    
    try:
        # Get form data
        data = request.form
        
        # Extract features
        age_years = float(data['age'])
        gender = int(data['gender'])
        height = float(data['height'])
        weight = float(data['weight'])
        ap_hi = float(data['ap_hi'])
        ap_lo = float(data['ap_lo'])
        cholesterol = int(data['cholesterol'])
        gluc = int(data['gluc'])
        smoke = int(data['smoke'])
        alco = int(data['alco'])
        active = int(data['active'])
        
        # Calculate BMI
        bmi = weight / ((height / 100) ** 2)
        bmi_category = get_bmi_category(bmi)
        
        # Create feature array
        features = np.array([[age_years, gender, height, weight, ap_hi, ap_lo, 
                             cholesterol, gluc, smoke, alco, active, bmi]])
        
        # Create DataFrame with feature names to avoid warning
        features_df = pd.DataFrame(features, columns=feature_names)
        
        # Scale features
        features_scaled = scaler.transform(features_df)
        
        # Get predictions from all base models
        xgb_pred_proba = float(xgb_model.predict_proba(features_scaled)[0, 1])
        lgb_pred_proba = float(lgb_model.predict_proba(features_scaled)[0, 1])
        cat_pred_proba = float(cat_model.predict_proba(features_scaled)[0, 1])
        mlp_pred_proba = float(mlp_model.predict_proba(features_scaled)[0, 1])
        tabnet_pred_proba = float(tabnet_model.predict_proba(features_scaled)[0, 1])
        dnn_pred_proba = float(dnn_model.predict(features_scaled, verbose=0)[0, 0])
        
        # Reshape for CNN-LSTM
        features_cnn = features_scaled.reshape(features_scaled.shape[0], features_scaled.shape[1], 1)
        cnn_lstm_pred_proba = float(cnn_lstm_model.predict(features_cnn, verbose=0)[0, 0])
        
        # Prepare all predictions
        predictions = {
            'XGBoost': {'probability': xgb_pred_proba, 'prediction': int(xgb_pred_proba > 0.5)},
            'LightGBM': {'probability': lgb_pred_proba, 'prediction': int(lgb_pred_proba > 0.5)},
            'CatBoost': {'probability': cat_pred_proba, 'prediction': int(cat_pred_proba > 0.5)},
            'MLP': {'probability': mlp_pred_proba, 'prediction': int(mlp_pred_proba > 0.5)},
            'TabNet': {'probability': tabnet_pred_proba, 'prediction': int(tabnet_pred_proba > 0.5)},
            'DNN': {'probability': dnn_pred_proba, 'prediction': int(dnn_pred_proba > 0.5)},
            'CNN-LSTM': {'probability': cnn_lstm_pred_proba, 'prediction': int(cnn_lstm_pred_proba > 0.5)},
        }
        
        # Calculate WEIGHTED ENSEMBLE (NEW!)
        if ensemble_weights is not None:
            # Use saved optimal weights
            model_order = ['XGBoost', 'LightGBM', 'CatBoost', 'MLP', 'TabNet', 'DNN', 'CNN-LSTM']
            all_probas = [xgb_pred_proba, lgb_pred_proba, cat_pred_proba, 
                         mlp_pred_proba, tabnet_pred_proba, dnn_pred_proba, cnn_lstm_pred_proba]
            
            weighted_pred_proba = sum(ensemble_weights[name] * proba 
                                     for name, proba in zip(model_order, all_probas))
            weighted_pred = int(weighted_pred_proba > 0.5)
            
            predictions['Weighted-Ensemble'] = {
                'probability': float(weighted_pred_proba), 
                'prediction': weighted_pred
            }
        else:
            # Fall back to simple voting
            all_probas = [xgb_pred_proba, lgb_pred_proba, cat_pred_proba, 
                         mlp_pred_proba, tabnet_pred_proba, dnn_pred_proba, cnn_lstm_pred_proba]
            voting_pred_proba = float(np.mean(all_probas))
            voting_pred = int(voting_pred_proba > 0.5)
            
            predictions['Simple-Voting'] = {
                'probability': voting_pred_proba, 
                'prediction': voting_pred
            }
        
        # Use ensemble models if available
        if meta_learner is not None:
            # Create meta-features
            meta_features = np.array([[xgb_pred_proba, lgb_pred_proba, cat_pred_proba, 
                                       mlp_pred_proba, tabnet_pred_proba, dnn_pred_proba, 
                                       cnn_lstm_pred_proba]])
            
            # Meta-learner prediction
            meta_pred_proba = float(meta_learner.predict_proba(meta_features)[0, 1])
            meta_pred = int(meta_learner.predict(meta_features)[0])
            
            predictions['Meta-Learner'] = {'probability': meta_pred_proba, 'prediction': meta_pred}
        
        if stacking_ensemble is not None:
            # Stacking ensemble prediction
            stacking_pred_proba = float(stacking_ensemble.predict_proba(features_scaled)[0, 1])
            stacking_pred = int(stacking_ensemble.predict(features_scaled)[0])
            
            predictions['Stacking-Ensemble'] = {'probability': stacking_pred_proba, 'prediction': stacking_pred}
        
        # Determine final prediction (priority: Stacking > Weighted > Meta > Voting)
        if 'Stacking-Ensemble' in predictions:
            final_probability = predictions['Stacking-Ensemble']['probability']
            final_prediction = predictions['Stacking-Ensemble']['prediction']
        elif 'Weighted-Ensemble' in predictions:
            final_probability = predictions['Weighted-Ensemble']['probability']
            final_prediction = predictions['Weighted-Ensemble']['prediction']
        elif 'Meta-Learner' in predictions:
            final_probability = predictions['Meta-Learner']['probability']
            final_prediction = predictions['Meta-Learner']['prediction']
        else:
            final_probability = predictions.get('Simple-Voting', predictions['XGBoost'])['probability']
            final_prediction = predictions.get('Simple-Voting', predictions['XGBoost'])['prediction']
        
        # Risk assessment
        risk_level = 'Low'
        if final_probability > 0.75:
            risk_level = 'Very High'
        elif final_probability > 0.6:
            risk_level = 'High'
        elif final_probability > 0.4:
            risk_level = 'Moderate'
        
        # Get personalized health advice
        health_advice = get_health_advice(features, risk_level, final_probability)
        
        # Render results template
        return render_template('results.html',
                             predictions=predictions,
                             final_prediction=final_prediction,
                             final_probability=final_probability,
                             risk_level=risk_level,
                             bmi=bmi,
                             bmi_category=bmi_category,
                             health_advice=health_advice,
                             patient_data={
                                 'age': age_years,
                                 'gender': 'Male' if gender == 2 else 'Female',
                                 'height': height,
                                 'weight': weight,
                                 'ap_hi': ap_hi,
                                 'ap_lo': ap_lo
                             })
        
    except Exception as e:
        return render_template('error.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for JSON requests"""
    if not models_loaded:
        return jsonify({'success': False, 'error': 'Models not loaded'}), 500
    
    try:
        data = request.get_json()
        
        # Extract and validate features
        required_fields = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 
                          'cholesterol', 'gluc', 'smoke', 'alco', 'active']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'success': False, 'error': f'Missing field: {field}'}), 400
        
        # Calculate BMI
        bmi = data['weight'] / ((data['height'] / 100) ** 2)
        
        # Create feature array
        features = np.array([[data['age'], data['gender'], data['height'], data['weight'], 
                             data['ap_hi'], data['ap_lo'], data['cholesterol'], data['gluc'], 
                             data['smoke'], data['alco'], data['active'], bmi]])
        
        # Create DataFrame with feature names
        features_df = pd.DataFrame(features, columns=feature_names)
        
        # Scale features
        features_scaled = scaler.transform(features_df)
        
        # Get predictions from all base models
        xgb_pred_proba = float(xgb_model.predict_proba(features_scaled)[0, 1])
        lgb_pred_proba = float(lgb_model.predict_proba(features_scaled)[0, 1])
        cat_pred_proba = float(cat_model.predict_proba(features_scaled)[0, 1])
        mlp_pred_proba = float(mlp_model.predict_proba(features_scaled)[0, 1])
        tabnet_pred_proba = float(tabnet_model.predict_proba(features_scaled)[0, 1])
        dnn_pred_proba = float(dnn_model.predict(features_scaled, verbose=0)[0, 0])
        
        # Reshape for CNN-LSTM
        features_cnn = features_scaled.reshape(features_scaled.shape[0], features_scaled.shape[1], 1)
        cnn_lstm_pred_proba = float(cnn_lstm_model.predict(features_cnn, verbose=0)[0, 0])
        
        # Calculate weighted ensemble
        if ensemble_weights is not None:
            model_order = ['XGBoost', 'LightGBM', 'CatBoost', 'MLP', 'TabNet', 'DNN', 'CNN-LSTM']
            all_probas = [xgb_pred_proba, lgb_pred_proba, cat_pred_proba, 
                         mlp_pred_proba, tabnet_pred_proba, dnn_pred_proba, cnn_lstm_pred_proba]
            
            final_pred_proba = float(sum(ensemble_weights[name] * proba 
                                        for name, proba in zip(model_order, all_probas)))
        elif meta_learner is not None:
            meta_features = np.array([[xgb_pred_proba, lgb_pred_proba, cat_pred_proba, 
                                       mlp_pred_proba, tabnet_pred_proba, dnn_pred_proba, 
                                       cnn_lstm_pred_proba]])
            final_pred_proba = float(meta_learner.predict_proba(meta_features)[0, 1])
        else:
            all_probas = [xgb_pred_proba, lgb_pred_proba, cat_pred_proba, 
                         mlp_pred_proba, tabnet_pred_proba, dnn_pred_proba, cnn_lstm_pred_proba]
            final_pred_proba = float(np.mean(all_probas))
        
        final_pred = int(final_pred_proba > 0.5)
        
        # Risk assessment
        risk_level = 'Low'
        if final_pred_proba > 0.75:
            risk_level = 'Very High'
        elif final_pred_proba > 0.6:
            risk_level = 'High'
        elif final_pred_proba > 0.4:
            risk_level = 'Moderate'
        
        result = {
            'success': True,
            'final_prediction': final_pred,
            'final_probability': final_pred_proba,
            'risk_level': risk_level,
            'bmi': float(bmi),
            'model_predictions': {
                'XGBoost': xgb_pred_proba,
                'LightGBM': lgb_pred_proba,
                'CatBoost': cat_pred_proba,
                'MLP': mlp_pred_proba,
                'TabNet': tabnet_pred_proba,
                'DNN': dnn_pred_proba,
                'CNN-LSTM': cnn_lstm_pred_proba
            },
            'ensemble_method': 'Weighted' if ensemble_weights else ('Meta' if meta_learner else 'Voting')
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/models')
def models_info():
    """Display model information"""
    try:
        with open('results/model_results.json', 'r') as f:
            results = json.load(f)
        return render_template('models.html', results=results)
    except:
        return render_template('models.html', results={})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)