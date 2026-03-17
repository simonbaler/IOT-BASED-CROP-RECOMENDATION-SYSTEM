
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os
import json
import plotly.express as px  # type: ignore
import plotly.graph_objects as go  # type: ignore
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from io import BytesIO
import base64
from pathlib import Path
import requests  # For weather API


# PDF export support (optional; fallback if not installed)
try:
    from fpdf import FPDF  # type: ignore[import]
except ImportError:
    FPDF = None

# ============== LANGUAGE TRANSLATIONS ==============
LANGUAGES = {
    'en': {
        'title': '🌾 Crop Recommendation System 🌾',
        'subtitle': 'Optimize your farming with AI&ML-powered crop recommendations!',
        'language': '🌐 Language',
        'predict': '🌟 Predict Best Crop',
        'predicting': '🔍 Analyzing your farm conditions...',
        'top_recommendations': '🏆 Top 3 Crop Recommendations',
        'recommended': '🥇 Recommended Crop',
        'confidence': 'Confidence',
        'insights': 'Farming Insights',
        'water_mgmt': 'Water Management',
        'soil_health': 'Soil Health',
        'pest_ctrl': 'Pest Control',
        'sunlight': 'Sunlight',
        'export_results': '📤 Export Results',
        'download_pdf': '📄 Download PDF',
        'download_csv': '📊 Download CSV',
        'download_json': '📋 Download JSON',
        'history': '📚 Prediction History',
        'no_history': 'No prediction history yet.',
        'analytics': '📊 Analytics & Insights',
        'feedback': '💬 User Feedback',
        'parameters': '📊 Crop Prediction',
        'input_params': '🌱 Input Parameters',
        'soil_nutrients': '🧪 Basic Soil Nutrients',
        'env_conditions': '🌡️ Environmental Conditions',
        'npk_values': 'Enter the NPK values for your soil',
        'nitrogen': 'Nitrogen (N)',
        'phosphorus': 'Phosphorus (P)',
        'potassium': 'Potassium (K)',
        'temperature': '🌡️ Temperature (°C)',
        'humidity': '💧 Humidity (%)',
        'ph': 'pH Level',
        'rainfall': '🌧️ Rainfall (mm)',
    },
    'es': {
        'title': '🌾 Sistema de Recomendación de Cultivos 🌾',
        'subtitle': '¡Optimiza tu agricultura con recomendaciones de cultivos con IA!',
        'language': '🌐 Idioma',
        'predict': '🌟 Predecir Mejor Cultivo',
        'predicting': '🔍 Analizando condiciones de tu granja...',
        'top_recommendations': '🏆 Top 3 Recomendaciones de Cultivos',
        'recommended': '🥇 Cultivo Recomendado',
        'confidence': 'Confianza',
        'insights': 'Información Agrícola',
        'water_mgmt': 'Gestión del Agua',
        'soil_health': 'Salud del Suelo',
        'pest_ctrl': 'Control de Plagas',
        'sunlight': 'Luz Solar',
        'export_results': '📤 Exportar Resultados',
        'download_pdf': '📄 Descargar PDF',
        'download_csv': '📊 Descargar CSV',
        'download_json': '📋 Descargar JSON',
        'history': '📚 Historial de Predicciones',
        'no_history': 'Sin historial de predicciones aún.',
        'analytics': '📊 Análisis e Información',
        'feedback': '💬 Comentarios del Usuario',
        'parameters': '📊 Predicción de Cultivo',
        'input_params': '🌱 Parámetros de Entrada',
        'soil_nutrients': '🧪 Nutrientes Básicos del Suelo',
        'env_conditions': '🌡️ Condiciones Ambientales',
        'npk_values': 'Ingrese los valores NPK de su suelo',
        'nitrogen': 'Nitrógeno (N)',
        'phosphorus': 'Fósforo (P)',
        'potassium': 'Potasio (K)',
        'temperature': '🌡️ Temperatura (°C)',
        'humidity': '💧 Humedad (%)',
        'ph': 'Nivel de pH',
        'rainfall': '🌧️ Precipitación (mm)',
    },
    'fr': {
        'title': '🌾 Système de Recommandation des Cultures 🌾',
        'subtitle': 'Optimisez votre agriculture avec des recommandations de cultures alimentées par l\'IA!',
        'language': '🌐 Langue',
        'predict': '🌟 Prédire la Meilleure Culture',
        'predicting': '🔍 Analyse de vos conditions agricoles...',
        'top_recommendations': '🏆 Top 3 Recommandations de Cultures',
        'recommended': '🥇 Culture Recommandée',
        'confidence': 'Confiance',
        'insights': 'Informations Agricoles',
        'water_mgmt': 'Gestion de l\'Eau',
        'soil_health': 'Santé du Sol',
        'pest_ctrl': 'Lutte Antiparasitaire',
        'sunlight': 'Ensoleillement',
        'export_results': '📤 Exporter les Résultats',
        'download_pdf': '📄 Télécharger PDF',
        'download_csv': '📊 Télécharger CSV',
        'download_json': '📋 Télécharger JSON',
        'history': '📚 Historique des Prédictions',
        'no_history': 'Aucun historique de production pour le moment.',
        'analytics': '📊 Analytique et Perspectives',
        'feedback': '💬 Commentaires des Utilisateurs',
        'parameters': '📊 Prédiction de Culture',
        'input_params': '🌱 Paramètres d\'Entrée',
        'soil_nutrients': '🧪 Nutriments Basiques du Sol',
        'env_conditions': '🌡️ Conditions Environnementales',
        'npk_values': 'Entrez les valeurs NPK de votre sol',
        'nitrogen': 'Azote (N)',
        'phosphorus': 'Phosphore (P)',
        'potassium': 'Potassium (K)',
        'temperature': '🌡️ Température (°C)',
        'humidity': '💧 Humidité (%)',
        'ph': 'Niveau pH',
        'rainfall': '🌧️ Précipitations (mm)',
    },
    'de': {
        'title': '🌾 Erntevorhersagesystem 🌾',
        'subtitle': 'Optimieren Sie Ihre Landwirtschaft mit KI-gestützten Ernteempfehlungen!',
        'language': '🌐 Sprache',
        'predict': '🌟 Beste Ernte Vorhersagen',
        'predicting': '🔍 Analysiere deine Bedingungen...',
        'top_recommendations': '🏆 Top 3 Ernteempfehlungen',
        'recommended': '🥇 Empfohlene Ernte',
        'confidence': 'Zuverlässigkeit',
        'insights': 'Landwirtschaftliche Erkenntnisse',
        'water_mgmt': 'Wasserwirtschaft',
        'soil_health': 'Bodengesundheit',
        'pest_ctrl': 'Schädlingsbekämpfung',
        'sunlight': 'Sonnenlicht',
        'export_results': '📤 Ergebnisse Exportieren',
        'download_pdf': '📄 PDF Herunterladen',
        'download_csv': '📊 CSV Herunterladen',
        'download_json': '📋 JSON Herunterladen',
        'history': '📚 Vorhersageverlauf',
        'no_history': 'Noch kein Vorhersageverlauf.',
        'analytics': '📊 Analysen & Erkenntnisse',
        'feedback': '💬 Benutzer Feedback',
        'parameters': '📊 Erntevorhersage',
        'input_params': '🌱 Eingabeparameter',
        'soil_nutrients': '🧪 Grundlegende Bodennährstoffe',
        'env_conditions': '🌡️ Umweltbedingungen',
        'npk_values': 'NPK-Werte des Bodens eingeben',
        'nitrogen': 'Stickstoff (N)',
        'phosphorus': 'Phosphor (P)',
        'potassium': 'Kalium (K)',
        'temperature': '🌡️ Temperatur (°C)',
        'humidity': '💧 Luftfeuchtigkeit (%)',
        'ph': 'pH-Wert',
        'rainfall': '🌧️ Niederschlag (mm)',
    },
    'hi': {
        'title': '🌾 फसल अनुशंसा प्रणाली 🌾',
        'subtitle': 'कृत्रिम बुद्धिमत्ता द्वारा संचालित फसल अनुशंसाओं के साथ अपनी खेती को अनुकूलित करें!',
        'language': '🌐 भाषा',
        'predict': '🌟 सर्वश्रेष्ठ फसल की भविष्यवाणी करें',
        'predicting': '🔍 आपकी खेत की स्थिति का विश्लेषण...',
        'top_recommendations': '🏆 शीर्ष 3 फसल अनुशंसाएं',
        'recommended': '🥇 अनुशंसित फसल',
        'confidence': 'विश्वास',
        'insights': 'कृषि अंतर्दृष्टि',
        'water_mgmt': 'जल प्रबंधन',
        'soil_health': 'मिट्टी का स्वास्थ्य',
        'pest_ctrl': 'कीट नियंत्रण',
        'sunlight': 'सूर्य का प्रकाश',
        'export_results': '📤 परिणाम निर्यात करें',
        'download_pdf': '📄 PDF डाउनलोड करें',
        'download_csv': '📊 CSV डाउनलोड करें',
        'download_json': '📋 JSON डाउनलोड करें',
        'history': '📚 भविष्यवाणी इतिहास',
        'no_history': 'अभी तक कोई भविष्यवाणी इतिहास नहीं।',
        'analytics': '📊 विश्लेषण और अंतर्दृष्टि',
        'feedback': '💬 उपयोगकर्ता प्रतिक्रिया',
        'parameters': '📊 फसल की भविष्यवाणी',
        'input_params': '🌱 इनपुट पैरामीटर',
        'soil_nutrients': '🧪 मिट्टी के मूल पोषक तत्व',
        'env_conditions': '🌡️ पर्यावरणीय स्थितियां',
        'npk_values': 'अपनी मिट्टी के NPK मान दर्ज करें',
        'nitrogen': 'नाइट्रोजन (N)',
        'phosphorus': 'फॉस्फोरस (P)',
        'potassium': 'पोटेशियम (K)',
        'temperature': '🌡️ तापमान (°C)',
        'humidity': '💧 आर्द्रता (%)',
        'ph': 'pH स्तर',
        'rainfall': '🌧️ वर्षा (मिमी)',
    }
}

# Paths for persistence
DATA_DIR = Path.cwd()
HISTORY_FILE = DATA_DIR / "prediction_history.json"
FEEDBACK_FILE = DATA_DIR / "feedback_data.json"



def load_json_file(path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def save_json_file(path, data):
    try:
        path.write_text(json.dumps(data, default=str, indent=2), encoding="utf-8")
    except Exception as e:
        st.error(f"Failed to save data to {path}: {e}")


def generate_prediction_pdf(prediction):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Crop Recommendation Report", ln=True, align="C")
    pdf.ln(5)

    timestamp = prediction.get("timestamp")
    if isinstance(timestamp, str):
        try:
            timestamp_dt = datetime.fromisoformat(timestamp)
            timestamp = timestamp_dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, f"Generated: {timestamp}", ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 8, "Top Recommendations:", ln=True)
    pdf.set_font("Helvetica", "", 12)
    for rank, (crop, prob) in enumerate(prediction.get("top_crops", []), start=1):
        pdf.cell(0, 7, f"{rank}. {crop} ({prob:.1%})", ln=True)

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 8, "Input Parameters:", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for key, value in prediction.get("input_data", {}).items():
        pdf.multi_cell(180, 6, f"- {key}: {value}")
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 8, "Notes:", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(180, 6, "This report was generated by the Crop Recommendation System. Use as guidance and consult local experts before taking action.")

    output = pdf.output(dest="S")
    if isinstance(output, str):
        return output.encode("latin1")
    if isinstance(output, bytearray):
        return bytes(output)
    return output

# ============== WEATHER API INTEGRATION ==============
def get_current_season():
    """Get current season based on date and hemisphere"""
    today = datetime.now()
    month = today.month
    
    if month in [12, 1, 2]:
        return "Winter ❄️", month
    elif month in [3, 4, 5]:
        return "Spring 🌱", month
    elif month in [6, 7, 8]:
        return "Summer ☀️", month
    else:
        return "Autumn 🍂", month

def fetch_weather_data(city, country=""):
    """Fetch real-time weather data using Open-Meteo API (free, no auth required)"""
    try:
        # Geocode the location using Open-Meteo geocoding API
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
        geo_response = requests.get(geo_url, timeout=5)
        
        if geo_response.status_code != 200 or not geo_response.json().get('results'):
            return None
        
        location = geo_response.json()['results'][0]
        latitude = location['latitude']
        longitude = location['longitude']
        place_name = f"{location['name']}, {location.get('admin1', '')}"
        
        # Fetch weather data
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,relative_humidity_2m,weather_code,precipitation&timezone=auto"
        weather_response = requests.get(weather_url, timeout=5)
        
        if weather_response.status_code != 200:
            return None
        
        weather_data = weather_response.json()['current']
        
        return {
            'location': place_name,
            'latitude': latitude,
            'longitude': longitude,
            'temperature': weather_data.get('temperature_2m', 25),
            'humidity': weather_data.get('relative_humidity_2m', 60),
            'rainfall': weather_data.get('precipitation', 10),
            'weather_code': weather_data.get('weather_code', 0)
        }
    except Exception as e:
        return None

def estimate_soil_ph_and_rainfall(city):
    """Estimate soil pH and rainfall based on region (simplified model)"""
    # This is a simplified estimation - in production, use soil databases
    city_lower = city.lower()
    
    # Default values
    soil_data = {
        'ph': 7.0,
        'rainfall': 100,
        'soil_moisture': 50,
        'organic_matter': 2.0
    }
    
    # Simple region-based adjustments
    if any(word in city_lower for word in ['forest', 'amazon', 'rain', 'tropical']):
        soil_data['ph'] = 5.5
        soil_data['rainfall'] = 200
        soil_data['organic_matter'] = 3.5
    elif any(word in city_lower for word in ['desert', 'arid', 'sahara']):
        soil_data['ph'] = 8.0
        soil_data['rainfall'] = 20
        soil_data['organic_matter'] = 1.0
    elif any(word in city_lower for word in ['mountain', 'hill']):
        soil_data['ph'] = 6.5
        soil_data['rainfall'] = 150
        soil_data['organic_matter'] = 2.5
    
    return soil_data

def suggest_season_crops(season, temperature, humidity):
    """Suggest crops based on season and current weather"""
    suggestions = {
        'Winter ❄️': ['Wheat', 'Barley', 'Peas', 'Broccoli'],
        'Spring 🌱': ['Rice', 'Corn', 'Potatoes', 'Tomatoes'],
        'Summer ☀️': ['Corn', 'Soybeans', 'Sunflower', 'Cotton'],
        'Autumn 🍂': ['Wheat', 'Chickpea', 'Mustard', 'Barley']
    }
    
    return suggestions.get(season, ['Rice', 'Wheat', 'Corn'])

def get_crop_care_info(crop_name):
    """Get pesticides, healthy growth tips, and growth enhancers for a specific crop"""
    crop_info = {
        'rice': {
            'pesticides': [
                'Imidacloprid - For stem borer control',
                'Lambda-cyhalothrin - For leaf folder management',
                'Carbofuran - For root nematode control',
                'Chlorpyrifos - For brown planthopper'
            ],
            'healthy_growth': [
                'Maintain 5-10 cm water level during vegetative stage',
                'Apply nitrogen in split doses (30-40 kg/ha)',
                'Ensure proper spacing (20x10 cm)',
                'Monitor for nutrient deficiencies regularly',
                'Practice crop rotation with legumes'
            ],
            'growth_enhancers': [
                'Vermicompost - 2-3 tons/ha for organic matter',
                'Azospirillum biofertilizer - For nitrogen fixation',
                'Silicon supplements - For disease resistance',
                'Seaweed extract - For stress tolerance and yield boost'
            ]
        },
        'wheat': {
            'pesticides': [
                'Deltamethrin - For aphids and thrips',
                'Carbendazim - For fungal diseases',
                'Mancozeb - For rust prevention',
                'Imidacloprid - For sucking pests'
            ],
            'healthy_growth': [
                'Sow at optimal depth (4-5 cm)',
                'Maintain soil moisture during critical stages',
                'Apply phosphorus at sowing (40-50 kg/ha)',
                'Control weeds within 30 days of sowing',
                'Avoid waterlogging conditions'
            ],
            'growth_enhancers': [
                'Gypsum - For calcium and sulfur supply',
                'Zinc sulfate - For zinc deficiency correction',
                'Biofertilizers (Azotobacter) - For nitrogen enhancement',
                'Humic acid - For root development and nutrient uptake'
            ]
        },
        'corn': {
            'pesticides': [
                'Cypermethrin - For corn borer control',
                'Dimethoate - For aphids and mites',
                'Carbaryl - For earworm management',
                'Metalaxyl - For downy mildew'
            ],
            'healthy_growth': [
                'Plant at 60x20 cm spacing for optimal yield',
                'Apply nitrogen in 3 split doses',
                'Ensure good drainage to prevent root rot',
                'Monitor for nutrient deficiencies (especially nitrogen)',
                'Practice intercropping with legumes'
            ],
            'growth_enhancers': [
                'Bone meal - For phosphorus supply',
                'Epsom salt (magnesium sulfate) - For chlorophyll production',
                'Molasses - As natural growth stimulant',
                'Fish emulsion - For balanced nutrient supply'
            ]
        },
        'cotton': {
            'pesticides': [
                'Acephate - For bollworm control',
                'Endosulfan - For sucking pests',
                'Monocrotophos - For aphids and jassids',
                'Quinalphos - For whitefly management'
            ],
            'healthy_growth': [
                'Maintain square spacing (75x30 cm)',
                'Apply potassium during boll formation',
                'Ensure proper irrigation scheduling',
                'Monitor for micronutrient deficiencies',
                'Practice integrated pest management'
            ],
            'growth_enhancers': [
                'Potassium nitrate - For fruit development',
                'Boron supplements - For flower and boll retention',
                'Calcium nitrate - For strong plant structure',
                'Amino acid fertilizers - For stress recovery'
            ]
        },
        'soybeans': {
            'pesticides': [
                'Chlorpyrifos - For stem fly control',
                'Quinalphos - For pod borer management',
                'Carbendazim - For fungal diseases',
                'Imidacloprid - For aphids'
            ],
            'healthy_growth': [
                'Inoculate seeds with Rhizobium culture',
                'Maintain soil pH between 6.0-7.0',
                'Apply phosphorus at sowing',
                'Control weeds during early growth',
                'Avoid water stress during pod filling'
            ],
            'growth_enhancers': [
                'Rhizobium inoculant - For nitrogen fixation',
                'Rock phosphate - For phosphorus availability',
                'Molybdenum supplements - For nitrogen metabolism',
                'Fulvic acid - For nutrient transport'
            ]
        },
        'potatoes': {
            'pesticides': [
                'Mancozeb - For late blight control',
                'Imidacloprid - For aphids and potato tuber moth',
                'Carbofuran - For nematodes',
                'Chlorpyrifos - For cutworms'
            ],
            'healthy_growth': [
                'Use certified disease-free seed tubers',
                'Maintain ridge height (15-20 cm)',
                'Apply earthing up at right time',
                'Monitor for virus symptoms',
                'Practice crop rotation (3-4 years)'
            ],
            'growth_enhancers': [
                'Potassium sulfate - For tuber quality',
                'Calcium chloride - For tuber firmness',
                'Seaweed extract - For stress tolerance',
                'Bio-stimulants - For root development'
            ]
        },
        'tomatoes': {
            'pesticides': [
                'Mancozeb - For fungal diseases',
                'Imidacloprid - For whiteflies and aphids',
                'Lambda-cyhalothrin - For fruit borer',
                'Copper oxychloride - For bacterial diseases'
            ],
            'healthy_growth': [
                'Provide support/staking for indeterminate varieties',
                'Maintain proper plant spacing (45x60 cm)',
                'Monitor for blossom end rot (calcium deficiency)',
                'Prune suckers for better fruit quality',
                'Ensure good air circulation'
            ],
            'growth_enhancers': [
                'Calcium nitrate - For fruit quality and BER prevention',
                'Potassium sulfate - For fruit ripening',
                'Boron - For flower and fruit set',
                'Silicon supplements - For disease resistance'
            ]
        }
    }
    
    # Default info for unknown crops
    default_info = {
        'pesticides': [
            'Consult local agricultural extension for region-specific recommendations',
            'Use integrated pest management approaches',
            'Monitor pest populations regularly',
            'Apply pesticides only when necessary'
        ],
        'healthy_growth': [
            'Maintain optimal soil moisture',
            'Monitor for nutrient deficiencies',
            'Practice proper spacing and planting depth',
            'Implement crop rotation practices',
            'Regular field monitoring and scouting'
        ],
        'growth_enhancers': [
            'Organic compost - For soil health improvement',
            'Biofertilizers - For beneficial microorganisms',
            'Micronutrient mixtures - For balanced nutrition',
            'Growth promoters - For stress tolerance'
        ]
    }
    
    crop_key = crop_name.lower().strip()
    return crop_info.get(crop_key, default_info)

# ============== ENHANCED WEATHER ANIMATION FUNCTIONS ==============
def create_rain_effect(num_drops=50, intensity="light"):
    """Create enhanced realistic rain effect"""
    rain_html = '<div class="rain-container">'
    heavy_drops = int(num_drops * 0.3) if intensity == "heavy" else 0

    for i in range(num_drops):
        left_pos = f"{i * (100/num_drops)}%"
        delay = f"{i * 0.1}s"
        duration = f"{1.5 + (i % 2)}s"
        is_heavy = "heavy" if i < heavy_drops else ""
        rain_html += f'<div class="rain-drop {is_heavy}" style="left: {left_pos}; animation-delay: {delay}; animation-duration: {duration};"></div>'
    rain_html += '</div>'
    return rain_html

def create_sun_effect():
    """Create enhanced animated sun effect"""
    return '''
    <div class="sun-container">
        <div class="sun">
            <div class="ray"></div>
            <div class="ray"></div>
            <div class="ray"></div>
            <div class="ray"></div>
        </div>
    </div>
    '''

def create_cloud_effect(num_clouds=3, cloud_type="cumulus"):
    """Create enhanced realistic cloud effect"""
    cloud_html = ''
    for i in range(num_clouds):
        delay = f"{i * 8}s"
        top_pos = 60 + i * 40
        cloud_html += f'<div class="cloud-container" style="top: {top_pos}px; animation-delay: {delay};"><div class="cloud {cloud_type}"></div></div>'
    return cloud_html

def create_snow_effect(num_flakes=30):
    """Create enhanced animated snow effect"""
    snow_html = '<div class="snow-container">'
    large_flakes = int(num_flakes * 0.2)
    bright_flakes = int(num_flakes * 0.1)

    for i in range(num_flakes):
        left_pos = f"{i * (100/num_flakes)}%"
        delay = f"{i * 0.3}s"
        duration = f"{4 + (i % 3)}s"
        flake_class = ""
        if i < large_flakes:
            flake_class = "large"
        elif i < large_flakes + bright_flakes:
            flake_class = "bright"
        snow_html += f'<div class="snow-flake {flake_class}" style="left: {left_pos}; animation-delay: {delay}; animation-duration: {duration};"></div>'
    snow_html += '</div>'
    return snow_html

def create_wind_effect(num_lines=5):
    """Create enhanced wind effect"""
    wind_html = '<div class="wind-container">'
    thick_lines = int(num_lines * 0.4)

    for i in range(num_lines):
        top_pos = f"{i * 6}px"
        delay = f"{i * 0.8}s"
        duration = f"{4 + (i % 2)}s"
        width = f"{120 + i*40}px"
        is_thick = "thick" if i < thick_lines else ""
        wind_html += f'<div class="wind-line {is_thick}" style="top: {top_pos}; width: {width}; animation-delay: {delay}; animation-duration: {duration};"></div>'
    wind_html += '</div>'
    return wind_html

def create_moon_effect():
    """Create animated moon effect"""
    return '''
    <div class="moon-container">
        <div class="moon"></div>
    </div>
    '''

def create_stars_effect(num_stars=50):
    """Create twinkling stars effect"""
    stars_html = '<div class="stars-container">'
    large_stars = int(num_stars * 0.15)
    bright_stars = int(num_stars * 0.1)

    for i in range(num_stars):
        left_pos = f"{(i * 137.5) % 100}%"  # Pseudo-random distribution
        top_pos = f"{(i * 97.3) % 70}%"    # Keep stars in upper portion
        delay = f"{i * 0.2}s"
        duration = f"{2 + (i % 3)}s"
        star_class = ""
        if i < large_stars:
            star_class = "large"
        elif i < large_stars + bright_stars:
            star_class = "bright"
        stars_html += f'<div class="star {star_class}" style="left: {left_pos}; top: {top_pos}; animation-delay: {delay}; animation-duration: {duration};"></div>'
    stars_html += '</div>'
    return stars_html

def create_lightning_effect():
    """Create lightning flash effect"""
    return '''
    <div class="lightning-container" id="lightning-flash">
        <div class="lightning-bolt" style="left: 70%; top: 20%;"></div>
    </div>
    '''

def create_fog_effect(num_particles=8):
    """Create fog/mist effect"""
    fog_html = '<div class="fog-container">'
    for i in range(num_particles):
        delay = f"{i * 2}s"
        duration = f"{15 + (i % 5)}s"
        fog_html += f'<div class="fog-particle" style="left: {i * 15}%; animation-delay: {delay}; animation-duration: {duration};"></div>'
    fog_html += '</div>'
    return fog_html

def create_planets_effect():
    """Create orbiting planets effect"""
    planets_html = '<div class="planets-container">'
    planets = [
        {"name": "mars", "color": "#CD5C5C", "size": "8px", "orbit": "60s", "distance": "200px"},
        {"name": "venus", "color": "#FFD700", "size": "12px", "orbit": "90s", "distance": "280px"},
        {"name": "jupiter", "color": "#DAA520", "size": "20px", "orbit": "120s", "distance": "350px"}
    ]

    for planet in planets:
        planets_html += f'''
        <div class="planet {planet['name']}"
             style="width: {planet['size']}; height: {planet['size']};
                    background: radial-gradient(circle, {planet['color']}, {planet['color']}88);
                    animation: orbit-{planet['name']} {planet['orbit']} linear infinite;
                    transform-origin: {planet['distance']} center;"></div>
        '''
    planets_html += '</div>'
    return planets_html

def create_constellations_effect():
    """Create constellation patterns"""
    constellations_html = '<div class="constellations-container">'

    # Orion constellation (simplified)
    orion_stars = [
        {"x": 20, "y": 30}, {"x": 25, "y": 35}, {"x": 30, "y": 30},
        {"x": 25, "y": 25}, {"x": 35, "y": 25}, {"x": 40, "y": 20}
    ]

    for i, star in enumerate(orion_stars):
        delay = f"{i * 0.5}s"
        constellations_html += f'''
        <div class="constellation-star" style="left: {star['x']}%; top: {star['y']}%;
             animation-delay: {delay};"></div>
        '''

    # Connect stars with lines (Orion's belt)
    belt_connections = [(1, 3), (3, 4), (1, 4)]  # Belt stars
    for conn in belt_connections:
        star1, star2 = orion_stars[conn[0]], orion_stars[conn[1]]
        constellations_html += f'''
        <div class="constellation-line"
             style="left: {star1['x']}%; top: {star1['y']}%;
                    width: {abs(star2['x'] - star1['x'])}%;
                    height: {abs(star2['y'] - star1['y'])}%;
                    transform: rotate({45 if star2['x'] > star1['x'] else -45}deg);"></div>
        '''

    constellations_html += '</div>'
    return constellations_html

def create_meteors_effect(num_meteors=3):
    """Create shooting stars/meteors effect"""
    meteors_html = '<div class="meteors-container">'
    for i in range(num_meteors):
        delay = f"{i * 8 + np.random.randint(0, 5)}s"
        duration = f"{2 + np.random.random() * 2}s"
        start_x = np.random.randint(10, 90)
        start_y = np.random.randint(10, 40)

        meteors_html += f'''
        <div class="meteor" style="left: {start_x}%; top: {start_y}%;
             animation-delay: {delay}; animation-duration: {duration};">
            <div class="meteor-tail"></div>
            <div class="meteor-head"></div>
        </div>
        '''
    meteors_html += '</div>'
    return meteors_html

def create_weather_transition_effect(from_weather, to_weather):
    """Create smooth transition effect between weather states"""
    transition_html = f'<div class="weather-transition {from_weather}-to-{to_weather}">'
    transition_html += '<div class="transition-overlay"></div>'
    transition_html += '</div>'
    return transition_html

def get_seasonal_background(season, is_night=False):
    """Get seasonal background class with night option"""
    if is_night:
        return 'night-bg'

    season_classes = {
        'Winter ❄️': 'winter-bg',
        'Spring 🌱': 'spring-bg',
        'Summer ☀️': 'summer-bg',
        'Autumn 🍂': 'autumn-bg'
    }
    """Get seasonal background class with night option"""
    if is_night:
        return 'night-bg'

    season_classes = {
        'Winter ❄️': 'winter-bg',
        'Spring 🌱': 'spring-bg',
        'Summer ☀️': 'summer-bg',
        'Autumn 🍂': 'autumn-bg'
    }
    return season_classes.get(season, 'spring-bg')

def render_enhanced_weather_effects(weather_data, season, is_night=False):
    """Render enhanced weather effects based on conditions"""
    effects_html = '<div class="seasonal-bg ' + get_seasonal_background(season, is_night) + '"></div>'

    if weather_data:
        temp = weather_data.get('temperature', 25)
        humidity = weather_data.get('humidity', 60)
        rainfall = weather_data.get('rainfall', 10)

        # Enhanced rain effect with intensity
        if rainfall > 25:
            effects_html += create_rain_effect(60, "heavy")
        elif rainfall > 15:
            effects_html += create_rain_effect(40, "light")

        # Enhanced snow effect for very cold temperatures
        if temp < 0:
            effects_html += create_snow_effect(40)

        # Sun effect for warm, clear conditions
        if not is_night and temp > 20 and humidity < 60 and rainfall < 10:
            effects_html += create_sun_effect()

        # Moon and stars for night mode
        if is_night:
            effects_html += create_moon_effect()
            effects_html += create_stars_effect(60)

        # Wind effect for moderate conditions
        if 15 <= temp <= 25 and 50 <= humidity <= 70:
            effects_html += create_wind_effect(6)

        # Lightning for stormy conditions
        if rainfall > 30 and humidity > 85:
            effects_html += create_lightning_effect()

        # Fog effect for high humidity
        if humidity > 90:
            effects_html += create_fog_effect(6)

        # Always show enhanced clouds
        cloud_type = "stratus" if humidity > 80 else "cumulus"
        effects_html += create_cloud_effect(3, cloud_type)

    else:
        # Default effects when no weather data
        if not is_night:
            effects_html += create_sun_effect()
        else:
            effects_html += create_moon_effect()
            effects_html += create_stars_effect(40)
        effects_html += create_cloud_effect(2, "cumulus")

    return effects_html

# Custom CSS for better styling with 3D effects
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

    * {
        font-family: 'Poppins', sans-serif !important;
    }

    /* Hide Streamlit's built-in expander icon container so it doesn't render as text */
    .streamlit-expanderHeaderIcon,
    .st-expanderHeaderIcon,
    [data-testid="stExpanderToggleIcon"] {
        display: none !important;
        visibility: hidden !important;
        font-size: 0 !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        border: none !important;
    }

    /* Hide any icon SVG or element that might render */
    .streamlit-expanderHeader svg,
    .st-expanderHeader svg,
    .streamlit-expanderHeader i,
    .st-expanderHeader i {
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
    }

    /* Hide any text content that Streamlit might insert with icon names */
    .streamlit-expanderHeader::before,
    .st-expanderHeader::before {
        content: "" !important;
        display: none !important;
    }

    /* Add our own emoji arrow indicator for expand/collapse */
    .streamlit-expanderHeader,
    .st-expanderHeader {
        position: relative !important;
        padding-right: 2.5rem !important;
    }

    .streamlit-expanderHeader::after,
    .st-expanderHeader::after {
        content: "▶️";
        position: absolute !important;
        right: 0.75rem !important;
        top: 50% !important;
        transform: translateY(-50%) !important;
        font-size: 1.1rem !important;
        transition: transform 0.2s ease !important;
    }

    .streamlit-expanderHeader[aria-expanded="true"]::after,
    .st-expanderHeader[aria-expanded="true"]::after {
        content: "🔽";
        transform: translateY(-50%) rotate(0deg) !important;
    }

    .main-header {
        font-size: 4.5rem;
        color: #2E8B57;
        text-align: center;
        font-weight: 800;
        margin-bottom: 3.5rem;
        margin-top: 2.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        background: linear-gradient(45deg, #2E8B57, #32CD32);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: 0.8px;
    }

    .sidebar-header {
        font-size: 1.8rem;
        color: #228B22;
        font-weight: 600;
        margin-bottom: 1.5rem;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
        display: flex;
        align-items: center;
        gap: 10px;
    }

    .prediction-box {
        background: linear-gradient(135deg, #f0f8f0 0%, #e8f5e8 100%);
        padding: 2.5rem;
        border-radius: 20px;
        border: 3px solid #2E8B57;
        text-align: center;
        font-size: 1.8rem;
        font-weight: 700;
        color: #2E8B57;
        box-shadow: 0 8px 25px rgba(46, 139, 87, 0.15);
        position: relative;
        overflow: hidden;
    }

    .prediction-box::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 5px;
        background: linear-gradient(90deg, #FFD700, #FFA500, #FF6347);
    }

    .input-section {
        background: linear-gradient(135deg, #f9f9f9 0%, #f0f0f0 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        border: 1px solid #e0e0e0;
    }

    /* Enhanced input fields with 3D effects */
    .stNumberInput input, .stSlider, .stSelectbox select {
        font-size: 18px !important;
        padding: 18px 18px !important;
        border-radius: 12px !important;
        border: 2px solid #ddd !important;
        min-height: 60px !important;
        width: 100% !important;
        background: linear-gradient(135deg, #ffffff 0%, #f8f8f8 100%) !important;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.1), 0 2px 10px rgba(0,0,0,0.12) !important;
        transition: all 0.3s ease !important;
    }

    .stNumberInput input:focus, .stSelectbox select:focus {
        border-color: #2E8B57 !important;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.1), 0 0 0 3px rgba(46, 139, 87, 0.2) !important;
        transform: translateY(-2px) !important;
    }

    .stNumberInput label, .stSlider label, .stSelectbox label {
        font-size: 16px !important;
        font-weight: 600 !important;
        color: #2E8B57 !important;
        margin-bottom: 10px !important;
        display: flex !important;
        align-items: center !important;
        gap: 8px !important;
    }

    /* Enhanced sidebar styling with attractive design */
    .css-1lcbmhc {  /* sidebar container */
        padding: 40px 25px !important;
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 50%, #dee2e6 100%) !important;
        border-right: 4px solid #2E8B57 !important;
        box-shadow: inset -5px 0 15px rgba(0,0,0,0.1) !important;
        position: relative !important;
    }

    .css-1lcbmhc::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 8px;
        background: linear-gradient(90deg, #FFD700, #FFA500, #FF6347, #DC143C);
        border-radius: 0 0 20px 20px;
    }

    .sidebar-header {
        font-size: 2rem;
        color: #228B22;
        font-weight: 700;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        display: flex;
        align-items: center;
        gap: 12px;
        background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(240,248,240,0.9) 100%);
        padding: 20px;
        border-radius: 15px;
        border: 2px solid #2E8B57;
        box-shadow: 0 6px 20px rgba(46, 139, 87, 0.15);
        position: relative;
        overflow: hidden;
    }

    .sidebar-header::before {
        content: '🌱';
        position: absolute;
        top: -10px;
        right: -10px;
        font-size: 3rem;
        opacity: 0.3;
        transform: rotate(15deg);
    }

    /* Section headers with enhanced styling */
    .sidebar .stMarkdown h4 {
        font-size: 1.7rem !important;
        font-weight: 800 !important;
        color: #1f6b3f !important;
        margin: 40px 0 25px 0 !important;
        padding: 18px 24px !important;
        background: linear-gradient(135deg, rgba(46, 139, 87, 0.12) 0%, rgba(50, 205, 50, 0.12) 100%) !important;
        border-radius: 14px !important;
        border-left: 6px solid #2E8B57 !important;
        box-shadow: 0 3px 12px rgba(46, 139, 87, 0.12) !important;
        display: flex !important;
        align-items: center !important;
        gap: 12px !important;
        letter-spacing: 0.7px !important;
    }

    /* Input field containers with better styling */
    .sidebar .stNumberInput, .sidebar .stSlider, .sidebar .stSelectbox {
        margin-bottom: 30px !important;
        background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(250,251,251,0.95) 100%) !important;
        padding: 22px !important;
        border-radius: 14px !important;
        border: 2px solid rgba(46, 139, 87, 0.25) !important;
        box-shadow: 0 3px 12px rgba(46, 139, 87, 0.1) !important;
        transition: all 0.3s ease !important;
    }

    .sidebar .stNumberInput:hover, .sidebar .stSlider:hover, .sidebar .stSelectbox:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 6px 20px rgba(46, 139, 87, 0.18) !important;
        border-color: rgba(46, 139, 87, 0.5) !important;
    }

    /* Enhanced input labels with icons */
    .sidebar .stMarkdown p strong {
        font-size: 16px !important;
        font-weight: 700 !important;
        color: #2E8B57 !important;
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
        margin-bottom: 12px !important;
        padding: 10px 14px !important;
        background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(240,248,240,0.95) 100%) !important;
        border-radius: 8px !important;
        border-left: 4px solid #2E8B57 !important;
        letter-spacing: 0.3px !important;
    }

    /* Progress indicator for input completion */
    .input-progress {
        position: fixed;
        top: 20px;
        right: 20px;
        width: 200px;
        background: rgba(255,255,255,0.95);
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        border: 2px solid #2E8B57;
        z-index: 1000;
    }

    .progress-bar {
        width: 100%;
        height: 8px;
        background: #e9ecef;
        border-radius: 4px;
        overflow: hidden;
        margin: 10px 0;
    }

    .progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #2E8B57, #32CD32);
        border-radius: 4px;
        transition: width 0.3s ease;
    }

    /* Tips section */
    .tips-section {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        border: 2px solid #ffc107;
        border-radius: 12px;
        padding: 15px;
        margin: 20px 0;
        box-shadow: 0 4px 12px rgba(255, 193, 7, 0.2);
    }

    .tips-section h5 {
        color: #856404;
        margin-bottom: 10px;
        font-weight: 600;
    }

    .tips-section ul {
        margin: 0;
        padding-left: 20px;
    }

    .tips-section li {
        color: #856404;
        margin-bottom: 5px;
        font-size: 14px;
    }

    /* Enhanced expander animations */
    .streamlit-expanderHeader,
    .st-expanderHeader {
        font-size: 16px !important;
        font-weight: 600 !important;
        color: #2E8B57 !important;
        background: linear-gradient(135deg, rgba(248,249,250,0.9) 0%, rgba(233,236,239,0.9) 100%) !important;
        border-radius: 12px !important;
        padding: 18px !important;
        border: 2px solid rgba(46, 139, 87, 0.3) !important;
        box-shadow: 0 3px 10px rgba(0,0,0,0.1) !important;
        transition: all 0.4s ease !important;
        display: flex !important;
        align-items: center !important;
        gap: 12px !important;
        position: relative !important;
        overflow: hidden !important;
    }

    .streamlit-expanderHeader::before,
    .st-expanderHeader::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(46, 139, 87, 0.1), transparent);
        transition: left 0.5s;
    }

    .streamlit-expanderHeader:hover,
    .st-expanderHeader:hover {
        background: linear-gradient(135deg, rgba(233,236,239,0.9) 0%, rgba(248,249,250,0.9) 100%) !important;
        transform: translateY(-3px) !important;
        box-shadow: 0 6px 20px rgba(46, 139, 87, 0.2) !important;
        border-color: rgba(46, 139, 87, 0.5) !important;
    }

    .streamlit-expanderHeader:hover::before,
    .st-expanderHeader:hover::before {
        left: 100%;
    }

    .streamlit-expanderContent {
        background: linear-gradient(135deg, rgba(250,250,250,0.95) 0%, rgba(245,245,245,0.95) 100%) !important;
        padding: 25px !important;
        border-radius: 0 0 12px 12px !important;
        border: 2px solid rgba(46, 139, 87, 0.2) !important;
        border-top: none !important;
        box-shadow: inset 0 3px 6px rgba(0,0,0,0.05) !important;
        animation: slideDown 0.3s ease-out;
    }

    @keyframes slideDown {
        from {
            opacity: 0;
            transform: translateY(-10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Floating action button style for tips */
    .floating-tip {
        position: fixed;
        bottom: 20px;
        left: 20px;
        width: 50px;
        height: 50px;
        background: linear-gradient(135deg, #2E8B57, #228B22);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 24px;
        cursor: pointer;
        box-shadow: 0 4px 15px rgba(46, 139, 87, 0.3);
        transition: all 0.3s ease;
        z-index: 1000;
        border: 3px solid white;
    }

    .floating-tip:hover {
        transform: scale(1.1);
        box-shadow: 0 6px 20px rgba(46, 139, 87, 0.4);
    }

    /* Enhanced button with 3D effect */
    .stButton button {
        font-size: 20px !important;
        padding: 18px 35px !important;
        border-radius: 15px !important;
        background: linear-gradient(135deg, #2E8B57 0%, #228B22 100%) !important;
        color: white !important;
        border: none !important;
        font-weight: 700 !important;
        min-height: 60px !important;
        width: 100% !important;
        box-shadow: 0 6px 20px rgba(46, 139, 87, 0.3), inset 0 1px 0 rgba(255,255,255,0.2) !important;
        transition: all 0.3s ease !important;
        position: relative !important;
        overflow: hidden !important;
    }

    .stButton button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s;
    }

    .stButton button:hover {
        background: linear-gradient(135deg, #228B22 0%, #2E8B57 100%) !important;
        transform: translateY(-3px) !important;
        box-shadow: 0 10px 30px rgba(46, 139, 87, 0.4), inset 0 1px 0 rgba(255,255,255,0.3) !important;
    }

    .stButton button:hover::before {
        left: 100%;
    }

    .stButton button:active {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 15px rgba(46, 139, 87, 0.3) !important;
    }

    /* Enhanced metric cards with 3D effect */
    .css-1xarl3l {  /* metric container */
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%) !important;
        border-radius: 15px !important;
        padding: 20px !important;
        border: 2px solid #e9ecef !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1) !important;
        transition: transform 0.3s ease !important;
    }

    .css-1xarl3l:hover {
        transform: translateY(-5px) !important;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15) !important;
    }

    /* Better spacing for main content */
    .main .block-container {
        padding-top: 3rem !important;
        padding-bottom: 3rem !important;
        max-width: 1400px !important;
        margin: 0 auto !important;
    }

    /* Enhanced expander styling */
    .streamlit-expanderHeader,
    .st-expanderHeader {
        font-size: 18px !important;
        font-weight: 600 !important;
        color: #2E8B57 !important;
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%) !important;
        border-radius: 12px !important;
        padding: 15px !important;
        border: 2px solid #e9ecef !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1) !important;
        transition: all 0.3s ease !important;
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
    }

    .streamlit-expanderHeader:hover,
    .st-expanderHeader:hover {
        background: linear-gradient(135deg, #e9ecef 0%, #f8f9fa 100%) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15) !important;
    }

    .streamlit-expanderContent {
        background: linear-gradient(135deg, #fafafa 0%, #f5f5f5 100%) !important;
        padding: 20px !important;
        border-radius: 0 0 12px 12px !important;
        border: 2px solid #e9ecef !important;
        border-top: none !important;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.05) !important;
    }

    /* Better column spacing */
    .css-1r6slb0 {  /* column container */
        padding: 0 15px !important;
    }

    /* Enhanced slider styling */
    .stSlider .css-1cpxqw2 {  /* slider track */
        background: linear-gradient(90deg, #2E8B57, #32CD32) !important;
        height: 6px !important;
        border-radius: 3px !important;
    }

    .stSlider .css-1cpxqw2 .css-1n76uvr {  /* slider thumb */
        background: linear-gradient(135deg, #228B22, #2E8B57) !important;
        border: 3px solid #fff !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2) !important;
        width: 20px !important;
        height: 20px !important;
    }

    /* Better selectbox styling */
    .stSelectbox select {
        background: linear-gradient(135deg, #ffffff 0%, #f8f8f8 100%) !important;
        border: 2px solid #ddd !important;
        border-radius: 12px !important;
        padding: 15px !important;
        font-size: 16px !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1) !important;
        transition: all 0.3s ease !important;
    }

    .stSelectbox select:focus {
        border-color: #2E8B57 !important;
        box-shadow: 0 0 0 3px rgba(46, 139, 87, 0.2), 0 4px 12px rgba(0,0,0,0.15) !important;
        transform: translateY(-2px) !important;
    }

    /* Center the main content better */
    .css-1y4p8pa {  /* main content container */
        max-width: 1400px !important;
        margin: 0 auto !important;
    }

    /* Improve markdown spacing */
    .stMarkdown {
        margin-bottom: 1.5rem !important;
    }

    /* Better spinner styling */
    .stSpinner {
        text-align: center !important;
        font-size: 20px !important;
        color: #2E8B57 !important;
        font-weight: 600 !important;
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #2E8B57, #228B22);
        border-radius: 10px;
    }

    /* Pulse animation for important elements */
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }

    .sidebar-header:hover {
        animation: pulse 2s infinite;
    }

    /* Enhanced input focus effects */
    .sidebar .stNumberInput input:focus, .sidebar .stSelectbox select:focus {
        border-color: #2E8B57 !important;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.1), 0 0 0 3px rgba(46, 139, 87, 0.2), 0 4px 12px rgba(46, 139, 87, 0.3) !important;
        transform: translateY(-3px) !important;
        background: linear-gradient(135deg, #ffffff 0%, #f0f8f0 100%) !important;
    }

    /* Success indicators for completed inputs */
    .input-completed {
        position: relative;
    }

    .input-completed::after {
        content: '✓';
        position: absolute;
        top: -5px;
        right: -5px;
        background: #28a745;
        color: white;
        border-radius: 50%;
        width: 20px;
        height: 20px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: bold;
        box-shadow: 0 2px 6px rgba(40, 167, 69, 0.3);
    }

    /* Enhanced progress bar styling */
    .stProgress > div > div {
        background: linear-gradient(90deg, #2E8B57, #32CD32, #228B22) !important;
        border-radius: 10px !important;
        box-shadow: 0 2px 6px rgba(46, 139, 87, 0.3) !important;
    }

    /* Better info boxes */
    .stAlert {
        background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(240,248,240,0.9) 100%) !important;
        border: 2px solid #2E8B57 !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 12px rgba(46, 139, 87, 0.2) !important;
    }

    /* Enhanced markdown styling in sidebar */
    .sidebar .stMarkdown p {
        color: #2E8B57 !important;
        font-weight: 500 !important;
        line-height: 1.6 !important;
    }

    /* Subtle background pattern for sidebar */
    .css-1lcbmhc::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background-image: radial-gradient(circle at 20% 80%, rgba(46, 139, 87, 0.03) 0%, transparent 50%),
                          radial-gradient(circle at 80% 20%, rgba(50, 205, 50, 0.03) 0%, transparent 50%),
                          radial-gradient(circle at 40% 40%, rgba(34, 139, 34, 0.02) 0%, transparent 50%);
        pointer-events: none;
        z-index: 0;
    }

    .sidebar .stMarkdown, .sidebar .stNumberInput, .sidebar .stSlider, .sidebar .stSelectbox {
        position: relative;
        z-index: 1;
    }

    /* ============== ENHANCED WEATHER ANIMATION EFFECTS ============== */

    /* Realistic Rain Animation */
    .rain-container {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: 999;
        overflow: hidden;
    }

    .rain-drop {
        position: absolute;
        width: 2px;
        height: 15px;
        background: linear-gradient(to bottom, rgba(255, 255, 255, 0.8), rgba(173, 216, 230, 0.9), rgba(135, 206, 235, 0.6));
        border-radius: 1px;
        box-shadow: 0 0 2px rgba(173, 216, 230, 0.5);
        animation: realistic-fall linear infinite;
    }

    .rain-drop.heavy {
        width: 3px;
        height: 25px;
        background: linear-gradient(to bottom, rgba(255, 255, 255, 0.9), rgba(173, 216, 230, 1), rgba(70, 130, 180, 0.8));
        box-shadow: 0 0 4px rgba(173, 216, 230, 0.8);
    }

    @keyframes realistic-fall {
        0% {
            transform: translateY(-20px) translateX(0px) rotate(0deg);
            opacity: 0;
        }
        10% {
            opacity: 1;
        }
        90% {
            opacity: 1;
        }
        100% {
            transform: translateY(100vh) translateX(10px) rotate(5deg);
            opacity: 0;
        }
    }

    /* Enhanced Sun Animation */
    .sun-container {
        position: fixed;
        top: 30px;
        right: 30px;
        width: 100px;
        height: 100px;
        z-index: 998;
        pointer-events: none;
        animation: sun-orbit 60s linear infinite;
    }

    .sun {
        width: 100%;
        height: 100%;
        background: radial-gradient(circle at 30% 30%, #FFF8DC 0%, #FFD700 30%, #FFA500 60%, #FF6347 100%);
        border-radius: 50%;
        box-shadow:
            0 0 20px rgba(255, 215, 0, 0.8),
            0 0 40px rgba(255, 165, 0, 0.6),
            0 0 80px rgba(255, 69, 0, 0.4),
            inset -20px -20px 40px rgba(255, 140, 0, 0.3);
        animation: sun-glow 4s ease-in-out infinite alternate, sun-rotate 20s linear infinite;
        position: relative;
    }

    .sun::before {
        content: '';
        position: absolute;
        top: -25px;
        left: 50%;
        transform: translateX(-50%);
        width: 6px;
        height: 40px;
        background: linear-gradient(to top, rgba(255, 215, 0, 0.8), transparent);
        border-radius: 3px;
        animation: ray-pulse 3s ease-in-out infinite;
        box-shadow: 0 0 10px rgba(255, 215, 0, 0.5);
    }

    .sun::after {
        content: '';
        position: absolute;
        bottom: -25px;
        left: 50%;
        transform: translateX(-50%);
        width: 6px;
        height: 40px;
        background: linear-gradient(to bottom, rgba(255, 215, 0, 0.8), transparent);
        border-radius: 3px;
        animation: ray-pulse 3s ease-in-out infinite reverse;
        box-shadow: 0 0 10px rgba(255, 215, 0, 0.5);
    }

    /* Add more sun rays */
    .sun .ray {
        position: absolute;
        background: linear-gradient(to right, rgba(255, 215, 0, 0.6), transparent);
        border-radius: 2px;
        animation: ray-pulse 2s ease-in-out infinite;
    }

    .sun .ray:nth-child(1) { top: -20px; left: 10px; width: 30px; height: 4px; transform: rotate(-45deg); }
    .sun .ray:nth-child(2) { top: 10px; right: -20px; width: 30px; height: 4px; transform: rotate(45deg); }
    .sun .ray:nth-child(3) { bottom: -20px; left: 10px; width: 30px; height: 4px; transform: rotate(45deg); }
    .sun .ray:nth-child(4) { bottom: 10px; left: -20px; width: 30px; height: 4px; transform: rotate(-45deg); }

    @keyframes sun-orbit {
        0% { transform: translateX(0px) translateY(0px); }
        25% { transform: translateX(10px) translateY(-5px); }
        50% { transform: translateX(0px) translateY(-10px); }
        75% { transform: translateX(-10px) translateY(-5px); }
        100% { transform: translateX(0px) translateY(0px); }
    }

    @keyframes sun-glow {
        0% {
            transform: scale(1);
            box-shadow: 0 0 20px rgba(255, 215, 0, 0.8), 0 0 40px rgba(255, 165, 0, 0.6), 0 0 80px rgba(255, 69, 0, 0.4);
        }
        100% {
            transform: scale(1.1);
            box-shadow: 0 0 30px rgba(255, 215, 0, 1), 0 0 60px rgba(255, 165, 0, 0.8), 0 0 120px rgba(255, 69, 0, 0.6);
        }
    }

    @keyframes sun-rotate {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }

    @keyframes ray-pulse {
        0%, 100% { opacity: 0.4; transform: translateX(-50%) scaleY(1); }
        50% { opacity: 1; transform: translateX(-50%) scaleY(1.3); }
    }

    /* Realistic Cloud Animation */
    .cloud-container {
        position: fixed;
        top: 60px;
        left: -150px;
        width: 150px;
        height: 80px;
        z-index: 997;
        pointer-events: none;
        animation: cloud-drift 25s linear infinite;
    }

    .cloud {
        width: 100%;
        height: 100%;
        background:
            radial-gradient(ellipse at 25% 25%, rgba(255, 255, 255, 0.9) 0%, rgba(240, 248, 255, 0.8) 50%, transparent 70%),
            radial-gradient(ellipse at 75% 25%, rgba(255, 255, 255, 0.8) 0%, rgba(240, 248, 255, 0.7) 50%, transparent 70%),
            radial-gradient(ellipse at 50% 75%, rgba(255, 255, 255, 0.7) 0%, rgba(240, 248, 255, 0.6) 50%, transparent 70%);
        border-radius: 50px 50px 0 0;
        position: relative;
        box-shadow:
            inset 0 -10px 20px rgba(0, 0, 0, 0.1),
            0 5px 15px rgba(0, 0, 0, 0.1);
        animation: cloud-bob 4s ease-in-out infinite;
    }

    .cloud::before {
        content: '';
        position: absolute;
        top: 25px;
        left: 25px;
        width: 100px;
        height: 50px;
        background:
            radial-gradient(ellipse at 30% 30%, rgba(255, 255, 255, 0.8) 0%, rgba(240, 248, 255, 0.7) 50%, transparent 70%),
            radial-gradient(ellipse at 70% 70%, rgba(255, 255, 255, 0.6) 0%, rgba(240, 248, 255, 0.5) 50%, transparent 70%);
        border-radius: 50px;
        animation: cloud-puff 6s ease-in-out infinite alternate;
    }

    .cloud.cumulus {
        background:
            radial-gradient(ellipse at 20% 20%, rgba(255, 255, 255, 0.95) 0%, rgba(240, 248, 255, 0.9) 40%, rgba(176, 196, 222, 0.7) 70%, transparent 85%),
            radial-gradient(ellipse at 80% 20%, rgba(255, 255, 255, 0.9) 0%, rgba(240, 248, 255, 0.8) 40%, rgba(176, 196, 222, 0.6) 70%, transparent 85%),
            radial-gradient(ellipse at 50% 80%, rgba(255, 255, 255, 0.8) 0%, rgba(240, 248, 255, 0.7) 40%, rgba(176, 196, 222, 0.5) 70%, transparent 85%);
        box-shadow:
            inset 0 -15px 30px rgba(0, 0, 0, 0.15),
            0 8px 25px rgba(0, 0, 0, 0.15),
            0 0 50px rgba(176, 196, 222, 0.3);
    }

    .cloud.stratus {
        height: 40px;
        background: linear-gradient(to bottom, rgba(255, 255, 255, 0.7), rgba(240, 248, 255, 0.5), transparent);
        border-radius: 50px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        animation: stratus-flow 30s linear infinite;
    }

    @keyframes cloud-drift {
        0% { transform: translateX(-150px) scale(1); }
        50% { transform: translateX(calc(50vw)) scale(1.1); }
        100% { transform: translateX(calc(100vw + 150px)) scale(1); }
    }

    @keyframes cloud-bob {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-5px); }
    }

    @keyframes cloud-puff {
        0% { transform: scale(1); opacity: 1; }
        100% { transform: scale(1.05); opacity: 0.9; }
    }

    @keyframes stratus-flow {
        0% { transform: translateX(0px) scaleX(1); }
        50% { transform: translateX(20px) scaleX(1.1); }
        100% { transform: translateX(0px) scaleX(1); }
    }

    /* Enhanced Snow Animation */
    .snow-container {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: 999;
        overflow: hidden;
    }

    .snow-flake {
        position: absolute;
        width: 6px;
        height: 6px;
        background: radial-gradient(circle, rgba(255, 255, 255, 0.9) 0%, rgba(240, 248, 255, 0.8) 50%, rgba(173, 216, 230, 0.6) 100%);
        border-radius: 50%;
        box-shadow: 0 0 3px rgba(255, 255, 255, 0.5);
        animation: snow-fall linear infinite;
    }

    .snow-flake.large {
        width: 10px;
        height: 10px;
        box-shadow: 0 0 5px rgba(255, 255, 255, 0.7);
    }

    @keyframes snow-fall {
        0% {
            transform: translateY(-10px) translateX(0px) rotate(0deg) scale(1);
            opacity: 0;
        }
        10% {
            opacity: 1;
        }
        50% {
            transform: translateY(50vh) translateX(20px) rotate(180deg) scale(1.2);
        }
        90% {
            opacity: 1;
        }
        100% {
            transform: translateY(100vh) translateX(40px) rotate(360deg) scale(0.8);
            opacity: 0;
        }
    }

    /* Enhanced Wind Animation */
    .wind-container {
        position: fixed;
        top: 35%;
        left: 0;
        width: 100%;
        height: 30px;
        pointer-events: none;
        z-index: 996;
        overflow: hidden;
    }

    .wind-line {
        position: absolute;
        height: 3px;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.7), rgba(240, 248, 255, 0.5), transparent);
        border-radius: 2px;
        box-shadow: 0 0 5px rgba(255, 255, 255, 0.3);
        animation: wind-blow linear infinite;
    }

    .wind-line.thick {
        height: 5px;
        box-shadow: 0 0 8px rgba(255, 255, 255, 0.5);
    }

    @keyframes wind-blow {
        0% {
            transform: translateX(-200px) scaleX(0.5);
            opacity: 0;
        }
        10% {
            opacity: 1;
            transform: translateX(-100px) scaleX(1);
        }
        90% {
            opacity: 1;
            transform: translateX(calc(100vw - 100px)) scaleX(1);
        }
        100% {
            transform: translateX(calc(100vw + 100px)) scaleX(0.5);
            opacity: 0;
        }
    }

    /* Moon Animation */
    .moon-container {
        position: fixed;
        top: 40px;
        left: 40px;
        width: 70px;
        height: 70px;
        z-index: 998;
        pointer-events: none;
        animation: moon-glow 8s ease-in-out infinite alternate;
    }

    .moon {
        width: 100%;
        height: 100%;
        background: radial-gradient(circle at 30% 30%, #F5F5F5 0%, #E8E8E8 40%, #D3D3D3 70%, #B8B8B8 100%);
        border-radius: 50%;
        box-shadow:
            0 0 15px rgba(248, 248, 255, 0.6),
            0 0 30px rgba(240, 248, 255, 0.4),
            inset -10px -10px 20px rgba(0, 0, 0, 0.2);
        position: relative;
        animation: moon-phase 30s linear infinite;
    }

    .moon::before {
        content: '';
        position: absolute;
        top: 15px;
        left: 15px;
        width: 25px;
        height: 25px;
        background: radial-gradient(circle, rgba(0, 0, 0, 0.3) 0%, rgba(0, 0, 0, 0.1) 50%, transparent 100%);
        border-radius: 50%;
        animation: crater-glow 4s ease-in-out infinite alternate;
    }

    .moon::after {
        content: '';
        position: absolute;
        bottom: 10px;
        right: 10px;
        width: 15px;
        height: 15px;
        background: radial-gradient(circle, rgba(0, 0, 0, 0.2) 0%, rgba(0, 0, 0, 0.1) 50%, transparent 100%);
        border-radius: 50%;
        animation: crater-glow 6s ease-in-out infinite alternate reverse;
    }

    @keyframes moon-glow {
        0% {
            box-shadow: 0 0 15px rgba(248, 248, 255, 0.6), 0 0 30px rgba(240, 248, 255, 0.4);
        }
        100% {
            box-shadow: 0 0 25px rgba(248, 248, 255, 0.8), 0 0 50px rgba(240, 248, 255, 0.6), 0 0 100px rgba(240, 248, 255, 0.3);
        }
    }

    @keyframes moon-phase {
        0% { transform: scale(1) rotate(0deg); }
        25% { transform: scale(1.05) rotate(90deg); }
        50% { transform: scale(1) rotate(180deg); }
        75% { transform: scale(0.95) rotate(270deg); }
        100% { transform: scale(1) rotate(360deg); }
    }

    @keyframes crater-glow {
        0% { opacity: 0.3; }
        100% { opacity: 0.6; }
    }

    /* Stars Animation */
    .stars-container {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: 995;
        overflow: hidden;
    }

    .star {
        position: absolute;
        width: 3px;
        height: 3px;
        background: rgba(255, 255, 255, 0.9);
        border-radius: 50%;
        box-shadow: 0 0 3px rgba(255, 255, 255, 0.8);
        animation: star-twinkle linear infinite;
    }

    .star.large {
        width: 5px;
        height: 5px;
        box-shadow: 0 0 6px rgba(255, 255, 255, 1), 0 0 12px rgba(173, 216, 230, 0.5);
    }

    .star.bright {
        background: rgba(255, 255, 255, 1);
        box-shadow: 0 0 8px rgba(255, 255, 255, 1), 0 0 16px rgba(173, 216, 230, 0.8);
    }

    @keyframes star-twinkle {
        0%, 100% { opacity: 0.3; transform: scale(1); }
        50% { opacity: 1; transform: scale(1.2); }
    }

    /* Lightning Effect */
    .lightning-container {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: 1000;
        overflow: hidden;
        display: none;
    }

    .lightning-bolt {
        position: absolute;
        width: 4px;
        height: 200px;
        background: linear-gradient(to bottom, rgba(255, 255, 255, 1), rgba(173, 216, 230, 0.8), transparent);
        box-shadow: 0 0 20px rgba(255, 255, 255, 1), 0 0 40px rgba(173, 216, 230, 0.8);
        clip-path: polygon(50% 0%, 30% 25%, 60% 50%, 20% 75%, 80% 100%);
        animation: lightning-flash 0.1s ease-in-out infinite alternate;
    }

    @keyframes lightning-flash {
        0% { opacity: 1; transform: scaleY(1); }
        100% { opacity: 0.7; transform: scaleY(0.9); }
    }

    /* Fog/Mist Effect */
    .fog-container {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        height: 200px;
        pointer-events: none;
        z-index: 994;
        overflow: hidden;
        background: linear-gradient(to top, rgba(240, 248, 255, 0.3), rgba(240, 248, 255, 0.1), transparent);
    }

    .fog-particle {
        position: absolute;
        width: 100px;
        height: 50px;
        background: radial-gradient(ellipse, rgba(255, 255, 255, 0.4) 0%, rgba(240, 248, 255, 0.2) 50%, transparent 100%);
        border-radius: 50%;
        animation: fog-drift linear infinite;
    }

    @keyframes fog-drift {
        0% { transform: translateX(-100px) translateY(0px) scale(1); opacity: 0; }
        10% { opacity: 0.6; }
        50% { transform: translateX(calc(50vw)) translateY(-10px) scale(1.2); opacity: 0.8; }
        90% { opacity: 0.6; }
        100% { transform: translateX(calc(100vw + 100px)) translateY(0px) scale(1); opacity: 0; }
    }

    /* Enhanced Seasonal Background Effects */
    .seasonal-bg {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: -1;
        transition: all 3s ease;
    }

    .spring-bg {
        background:
            linear-gradient(135deg, #E8F5E8 0%, #F1F8E9 30%, #FFF3E0 70%, #E8F5E8 100%),
            radial-gradient(circle at 20% 20%, rgba(144, 238, 144, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 80% 80%, rgba(255, 255, 224, 0.1) 0%, transparent 50%);
    }

    .summer-bg {
        background:
            linear-gradient(135deg, #FFF8E1 0%, #FFECB3 30%, #FFE082 70%, #FFF8E1 100%),
            radial-gradient(circle at 30% 30%, rgba(255, 215, 0, 0.08) 0%, transparent 50%),
            radial-gradient(circle at 70% 70%, rgba(255, 165, 0, 0.06) 0%, transparent 50%);
    }

    .autumn-bg {
        background:
            linear-gradient(135deg, #FFF3E0 0%, #FFCC80 30%, #FFAB91 70%, #FFF3E0 100%),
            radial-gradient(circle at 25% 25%, rgba(255, 140, 0, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 75% 75%, rgba(255, 69, 0, 0.08) 0%, transparent 50%);
    }

    .winter-bg {
        background:
            linear-gradient(135deg, #F3E5F5 0%, #E1F5FE 30%, #F3E5F5 70%, #E1F5FE 100%),
            radial-gradient(circle at 40% 40%, rgba(173, 216, 230, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 60% 60%, rgba(240, 248, 255, 0.08) 0%, transparent 50%);
    }

    .night-bg {
        background:
            linear-gradient(135deg, #191970 0%, #000080 30%, #191970 70%, #000080 100%),
            radial-gradient(circle at 50% 50%, rgba(25, 25, 112, 0.3) 0%, transparent 70%);
    }

    /* Weather Effect Toggle */
    .weather-toggle {
        position: fixed;
        bottom: 20px;
        right: 20px;
        background: rgba(46, 139, 87, 0.9);
        color: white;
        border: none;
        border-radius: 50%;
        width: 50px;
        height: 50px;
        cursor: pointer;
        font-size: 24px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: all 0.3s ease;
        z-index: 1000;
    }

    .weather-toggle:hover {
        transform: scale(1.1);
        box-shadow: 0 6px 20px rgba(0,0,0,0.4);
    }
</style>
""", unsafe_allow_html=True)

# ============== LANGUAGE SELECTOR ==============
if 'language' not in st.session_state:
    st.session_state.language = 'en'

st.sidebar.markdown("---")
st.sidebar.selectbox(
    "🌐 Select Language / 选择语言 / Sélectionner la langue",
    ['en', 'es', 'fr', 'de', 'hi'],
    format_func=lambda x: {'en': '🇬🇧 English', 'es': '🇪🇸 Español', 'fr': '🇫🇷 Français', 'de': '🇩🇪 Deutsch', 'hi': '🇮🇳 हिंदी'}[x],
    key='language'
)
st.sidebar.markdown("---")

st.sidebar.markdown("---")

# Get current language dictionary
lang = LANGUAGES.get(st.session_state.language, LANGUAGES['en'])

# ============== WEATHER EFFECTS CONTROLS ==============
# Initialize weather effects state
if 'weather_effects_enabled' not in st.session_state:
    st.session_state.weather_effects_enabled = True

if 'night_mode' not in st.session_state:
    st.session_state.night_mode = False

if 'current_weather_data' not in st.session_state:
    st.session_state.current_weather_data = None

if 'current_season' not in st.session_state:
    st.session_state.current_season = get_current_season()[0]

# New animation control states
if 'animation_speed' not in st.session_state:
    st.session_state.animation_speed = 1.0  # 0.5x to 2.0x speed

if 'sound_effects_enabled' not in st.session_state:
    st.session_state.sound_effects_enabled = False

if 'show_additional_celestial' not in st.session_state:
    st.session_state.show_additional_celestial = False

if 'interactive_weather_mode' not in st.session_state:
    st.session_state.interactive_weather_mode = False

if 'current_weather_state' not in st.session_state:
    st.session_state.current_weather_state = "auto"  # auto, sunny, rainy, snowy, stormy

# Weather effects controls in sidebar
st.sidebar.markdown("### 🌤️ Weather Effects")
col1, col2 = st.sidebar.columns(2)
with col1:
    weather_toggle = st.sidebar.checkbox(
        "Enable Animations",
        value=st.session_state.weather_effects_enabled,
        help="Show animated weather effects based on current conditions"
    )
with col2:
    night_toggle = st.sidebar.checkbox(
        "🌙 Night Mode",
        value=st.session_state.night_mode,
        help="Switch to night theme with moon and stars"
    )

# Sound effects toggle
sound_toggle = st.sidebar.checkbox(
    "🔊 Sound Effects",
    value=st.session_state.sound_effects_enabled,
    help="Enable optional audio effects for rain and thunder"
)

# Additional celestial bodies toggle
celestial_toggle = st.sidebar.checkbox(
    "⭐ Additional Celestial",
    value=st.session_state.show_additional_celestial,
    help="Show planets, constellations, and meteors in night mode"
)

# Interactive weather mode
interactive_toggle = st.sidebar.checkbox(
    "🎮 Interactive Mode",
    value=st.session_state.interactive_weather_mode,
    help="Click on the screen to change weather conditions"
)

# Manual weather state selector (when interactive mode is enabled)
if st.session_state.interactive_weather_mode:
    st.sidebar.markdown("**Manual Weather State:**")
    weather_states = ["auto", "sunny", "rainy", "snowy", "stormy", "foggy", "windy"]
    weather_emojis = {"auto": "🤖", "sunny": "☀️", "rainy": "🌧️", "snowy": "❄️", "stormy": "⛈️", "foggy": "🌫️", "windy": "💨"}
    weather_labels = [f"{weather_emojis[state]} {state.title()}" for state in weather_states]
    current_index = weather_states.index(st.session_state.current_weather_state)
    selected_weather = st.sidebar.selectbox(
        "Weather Override",
        weather_labels,
        index=current_index,
        help="Manually set weather conditions (overrides automatic detection)"
    )
    selected_state = weather_states[weather_labels.index(selected_weather)]
    if selected_state != st.session_state.current_weather_state:
        st.session_state.current_weather_state = selected_state
        st.rerun()

# Update session state
if weather_toggle != st.session_state.weather_effects_enabled:
    st.session_state.weather_effects_enabled = weather_toggle
    st.rerun()

if night_toggle != st.session_state.night_mode:
    st.session_state.night_mode = night_toggle
    st.rerun()

if sound_toggle != st.session_state.sound_effects_enabled:
    st.session_state.sound_effects_enabled = sound_toggle
    st.rerun()

if celestial_toggle != st.session_state.show_additional_celestial:
    st.session_state.show_additional_celestial = celestial_toggle
    st.rerun()

if interactive_toggle != st.session_state.interactive_weather_mode:
    st.session_state.interactive_weather_mode = interactive_toggle
    st.rerun()

# Display current weather effects status
if st.session_state.weather_effects_enabled:
    current_season = st.session_state.current_season
    weather_data = st.session_state.current_weather_data
    is_night = st.session_state.night_mode
    
    # Weather Effects Information in Dropdown Box
    with st.sidebar.expander("🌤️ Weather Effects ▶️", expanded=False):
        # Animation speed control inside the dropdown
        st.markdown("**Animation Speed:**")
        speed_options = {"0.5x (Slow)": 0.5, "1.0x (Normal)": 1.0, "1.5x (Fast)": 1.5, "2.0x (Very Fast)": 2.0}
        speed_labels = list(speed_options.keys())
        current_speed_label = [k for k, v in speed_options.items() if v == st.session_state.animation_speed][0]
        speed_index = speed_labels.index(current_speed_label)
        selected_speed = st.selectbox(
            "Speed Multiplier",
            speed_labels,
            index=speed_index,
            help="Control the speed of all weather animations",
            key="animation_speed_selectbox"
        )
        st.session_state.animation_speed = speed_options[selected_speed]
        
        st.markdown(f"**Current Season:** {current_season}")
        if is_night:
            st.markdown("**Mode:** 🌙 Night")
        else:
            st.markdown("**Mode:** ☀️ Day")
            
        if weather_data:
            st.markdown(f"**Location:** {weather_data.get('location', 'Unknown')}")
            st.markdown("**Active Effects:**")
            
            temp = weather_data.get('temperature', 25)
            humidity = weather_data.get('humidity', 60)
            rainfall = weather_data.get('rainfall', 10)
            
            effects = []
            if not is_night:
                if rainfall > 25:
                    effects.append("🌧️ Heavy Rain")
                elif rainfall > 15:
                    effects.append("🌧️ Light Rain")
                elif rainfall > 20 or humidity > 80:
                    effects.append("🌧️ Rain")
                if temp < 0:
                    effects.append("❄️ Snow")
                if temp > 20 and humidity < 60 and rainfall < 10:
                    effects.append("☀️ Sun")
            else:
                effects.append("🌙 Moon")
                effects.append("⭐ Stars")
                
            if 15 <= temp <= 25 and 50 <= humidity <= 70:
                effects.append("💨 Wind")
            if rainfall > 30 and humidity > 85:
                effects.append("⚡ Lightning")
            if humidity > 90:
                effects.append("🌫️ Fog")
            effects.append("☁️ Clouds")
            
            for effect in effects:
                st.markdown(f"• {effect}")
        else:
            st.markdown("*No weather data - using seasonal defaults*")
            if is_night:
                st.markdown("**Active Effects:** 🌙 Moon, ⭐ Stars, ☁️ Clouds")
            else:
                st.markdown("**Active Effects:** ☀️ Sun, ☁️ Clouds")

st.sidebar.markdown("---")

# Title with emoji (multilingual)
st.markdown(f'<div class="main-header">{lang["title"]}</div>', unsafe_allow_html=True)
st.markdown(f"### {lang['subtitle']}")

# ============== ENHANCED WEATHER EFFECTS RENDERING ==============
# Render weather effects if enabled
if st.session_state.weather_effects_enabled:
    weather_data = st.session_state.current_weather_data
    season = st.session_state.current_season
    is_night = st.session_state.night_mode
    effects_html = render_enhanced_weather_effects(weather_data, season, is_night)
    st.markdown(effects_html, unsafe_allow_html=True)

# Weather effects toggle button (floating)
st.markdown("""
<button class="weather-toggle" onclick="this.style.display='none'; window.location.reload();" title="Toggle Weather Effects">
🌤️
</button>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_scaler():
    try:
        if os.path.exists("model.pkl") and os.path.exists("scaler.pkl"):
            with open("model.pkl", "rb") as f:
                model = pickle.load(f)
            with open("scaler.pkl", "rb") as f:
                scaler = pickle.load(f)
            return model, scaler
        else:
            # Fallback: train simple model from csv
            df = pd.read_csv("Crop_recommendationV2.csv")
            X = df.drop(columns=['label'])
            y = df['label']
            X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            model = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
            model.fit(X_train_scaled, y_train)
            return model, scaler
    except Exception as e:
        st.error(f"Model load error: {e}. Using fallback.")
        class DummyModel:
            def predict(self, X):
                return ['Rice']
        class DummyScaler:
            def transform(self, X):
                return X
        return DummyModel(), DummyScaler()

model, scaler = load_model_scaler()

# Initialize session state for new features with persistence
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = load_json_file(HISTORY_FILE, [])

if 'feedback_data' not in st.session_state:
    st.session_state.feedback_data = load_json_file(FEEDBACK_FILE, [])

if 'current_prediction' not in st.session_state:
    st.session_state.current_prediction = None

# Sidebar for inputs
st.sidebar.markdown('<div class="sidebar-header">🌱 <span style="vertical-align: middle;">Input Parameters</span></div>', unsafe_allow_html=True)
st.sidebar.markdown("Enter the soil and environmental conditions for your farm:")
st.sidebar.markdown("---")

# Tips section for user guidance
st.sidebar.markdown("""
<div class="tips-section">
<h5>Quick Tips</h5>
<ul>
<li>Use accurate soil test results for best predictions</li>
<li>Consider local climate patterns</li>
<li>Advanced parameters help fine-tune recommendations</li>
</ul>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

# Group inputs into sections with better spacing
st.sidebar.markdown("#### 🧪 Basic Soil Nutrients")
st.sidebar.markdown("**Enter the NPK values for your soil:**")

# Create a more spacious layout for nutrients with completion indicators
nutrient_col1, nutrient_col2, nutrient_col3 = st.sidebar.columns([1, 1, 1])
with nutrient_col1:
    st.markdown('<div class="input-completed">**🟢 Nitrogen (N)**</div>', unsafe_allow_html=True)
    N = st.number_input("kg/ha", min_value=0.0, value=50.0, key="nitrogen", help="Amount of Nitrogen in soil (kg/ha)", label_visibility="collapsed")

with nutrient_col2:
    st.markdown('<div class="input-completed">**🟡 Phosphorus (P)**</div>', unsafe_allow_html=True)
    P = st.number_input("kg/ha", min_value=0.0, value=50.0, key="phosphorus", help="Amount of Phosphorus in soil (kg/ha)", label_visibility="collapsed")

with nutrient_col3:
    st.markdown('<div class="input-completed">**🟠 Potassium (K)**</div>', unsafe_allow_html=True)
    K = st.number_input("kg/ha", min_value=0.0, value=50.0, key="potassium", help="Amount of Potassium in soil (kg/ha)", label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("#### 🌡️ Environmental Conditions")
st.sidebar.markdown("**Weather and soil conditions:**")

# Environmental conditions in better layout with visual indicators
env_col1, env_col2 = st.sidebar.columns([1, 1])
with env_col1:
    st.markdown('<div class="input-completed">**🌡️ Temperature (°C)**</div>', unsafe_allow_html=True)
    temperature = st.slider("Temperature", min_value=0.0, max_value=50.0, value=25.0, key="temp", help="Average temperature", label_visibility="collapsed")

    st.markdown('<div class="input-completed">**🧪 pH Level**</div>', unsafe_allow_html=True)
    ph = st.slider("pH Level", min_value=0.0, max_value=14.0, value=7.0, key="ph", help="Soil pH level", label_visibility="collapsed")

with env_col2:
    st.markdown('<div class="input-completed">**💧 Humidity (%)**</div>', unsafe_allow_html=True)
    humidity = st.slider("Humidity", min_value=0.0, max_value=100.0, value=60.0, key="humidity", help="Relative humidity", label_visibility="collapsed")

    st.markdown('<div class="input-completed">**🌧️ Rainfall (mm)**</div>', unsafe_allow_html=True)
    rainfall = st.slider("Rainfall", min_value=0.0, max_value=500.0, value=100.0, key="rainfall", help="Annual rainfall", label_visibility="collapsed")

# Progress indicator
st.sidebar.markdown("---")
st.sidebar.markdown("#### 📊 Input Progress")
progress_col1, progress_col2 = st.sidebar.columns([3, 1])
with progress_col1:
    st.markdown("**Completion Status:**")
    progress_bar = st.progress(0.75)  # 75% complete with basic inputs
    st.markdown("*75% - Add advanced parameters for better accuracy*")
with progress_col2:
    st.markdown("**🎯**")
    st.markdown("**Target:** 100%")

st.sidebar.markdown("---")
st.sidebar.markdown("#### 🌿 Advanced Parameters")
st.sidebar.markdown("**Additional soil and farming factors:**")
st.sidebar.markdown("*Expand sections below for detailed parameters*")

with st.sidebar.expander("🌱 Soil Properties ▶️", expanded=False):
    st.markdown("**Detailed soil characteristics for precise recommendations:**")
    soil_col1, soil_col2 = st.sidebar.columns([1, 1])
    with soil_col1:
        st.markdown("**🌿 Soil Moisture (%)**")
        soil_moisture = st.slider("Soil Moisture", min_value=0.0, max_value=100.0, value=50.0, key="soil_moisture", label_visibility="collapsed")

        st.markdown("**🌾 Organic Matter (%)**")
        organic_matter = st.slider("Organic Matter", min_value=0.0, max_value=10.0, value=2.0, key="organic_matter", label_visibility="collapsed")

    with soil_col2:
        st.markdown("**🏔️ Soil Type**")
        soil_type = st.selectbox("Soil Type", options=[1, 2, 3], format_func=lambda x: ["Sandy", "Loamy", "Clay"][x-1], key="soil_type", label_visibility="collapsed")

        st.markdown("**🌬️ CO2 Concentration (ppm)**")
        co2_concentration = st.slider("CO2 Concentration", min_value=300.0, max_value=1000.0, value=400.0, key="co2", label_visibility="collapsed")

with st.sidebar.expander("🌤️ Environmental Factors ▶️", expanded=False):
    st.markdown("**Advanced environmental considerations:**")
    env_adv_col1, env_adv_col2 = st.sidebar.columns([1, 1])
    with env_adv_col1:
        st.markdown("**☀️ Sunlight Exposure (hours/day)**")
        sunlight_exposure = st.slider("Sunlight Exposure", min_value=0.0, max_value=24.0, value=8.0, key="sunlight", label_visibility="collapsed")

        st.markdown("**💨 Wind Speed (km/h)**")
        wind_speed = st.slider("Wind Speed", min_value=0.0, max_value=50.0, value=10.0, key="wind", label_visibility="collapsed")

    with env_adv_col2:
        st.markdown("**❄️ Frost Risk (scale 1-100)**")
        frost_risk = st.slider("Frost Risk", min_value=0.0, max_value=100.0, value=10.0, key="frost", label_visibility="collapsed")

        st.markdown("**🏙️ Urban Area Proximity (km)**")
        urban_area_proximity = st.slider("Urban Area Proximity", min_value=0.0, max_value=100.0, value=10.0, key="urban", label_visibility="collapsed")

with st.sidebar.expander("🚜 Farming Practices ▶️", expanded=False):
    st.markdown("**Current farming methods and crop management:**")
    farm_col1, farm_col2 = st.sidebar.columns([1, 1])
    with farm_col1:
        st.markdown("**💦 Irrigation Frequency**")
        irrigation_frequency = st.selectbox("Irrigation Frequency", options=[1, 2, 3, 4], format_func=lambda x: ["Daily", "Weekly", "Bi-weekly", "Monthly"][x-1], key="irrigation", label_visibility="collapsed")

        st.markdown("**🌱 Fertilizer Usage (kg/ha)**")
        fertilizer_usage = st.slider("Fertilizer Usage", min_value=0.0, max_value=500.0, value=100.0, key="fertilizer", label_visibility="collapsed")

        st.markdown("**🌱 Growth Stage**")
        growth_stage = st.selectbox("Growth Stage", options=[1, 2, 3], format_func=lambda x: ["Seedling", "Vegetative", "Reproductive"][x-1], key="growth", label_visibility="collapsed")

    with farm_col2:
        st.markdown("**📏 Crop Density (plants/m²)**")
        crop_density = st.slider("Crop Density", min_value=1.0, max_value=50.0, value=10.0, key="density", label_visibility="collapsed")

        st.markdown("**🐛 Pest Pressure (scale 1-100)**")
        pest_pressure = st.slider("Pest Pressure", min_value=0.0, max_value=100.0, value=20.0, key="pest", label_visibility="collapsed")

        st.markdown("**🏞️ Water Source Type**")
        water_source_type = st.selectbox("Water Source Type", options=[1, 2, 3], format_func=lambda x: ["Groundwater", "Surface Water", "Rainwater"][x-1], key="water_source", label_visibility="collapsed")

with st.sidebar.expander("💧 Water Management ▶️", expanded=False):
    st.markdown("**Water usage and efficiency metrics:**")
    water_col1, water_col2 = st.sidebar.columns([1, 1])
    with water_col1:
        st.markdown("**💧 Water Usage Efficiency (%)**")
        water_usage_efficiency = st.slider("Water Usage Efficiency", min_value=0.0, max_value=100.0, value=80.0, key="water_efficiency", label_visibility="collapsed")
    with water_col2:
        st.markdown("**More water management features coming soon!**")
        st.info("More water management features coming soon!")

st.sidebar.markdown("---")

# ============== PREDICT BY SEASONS FEATURE ==============
# Store auto-detected values separately to avoid session state conflicts
if 'auto_detected_values' not in st.session_state:
    st.session_state.auto_detected_values = None

with st.sidebar.expander("🌍 Predict by Season (Weather API) ▶️", expanded=False):
    st.markdown("**Auto-detect weather and season conditions**")
    
    season_col1, season_col2 = st.columns([2, 1])
    with season_col1:
        location_input = st.text_input("📍 Enter Location (City, Country)", placeholder="e.g., Mumbai, India", help="Enter your farming location")
    with season_col2:
        st.markdown("")  # Spacing
        auto_detect = st.button("🔍 Auto-Detect", key="auto_detect_btn")
    
    st.markdown("---")
    
    if auto_detect and location_input:
        with st.spinner("🌐 Fetching weather data..."):
            weather_data = fetch_weather_data(location_input)
            
            if weather_data:
                current_season, current_month = get_current_season()
                soil_data = estimate_soil_ph_and_rainfall(location_input)
                suggested_crops = suggest_season_crops(current_season, weather_data['temperature'], weather_data['humidity'])
                
                st.success(f"✅ Data fetched successfully for {weather_data['location']}!")
                
                # Display fetched data in organized cards - now in a collapsible section to save space
                with st.expander("🌤️ Weather Information (Click to expand)", expanded=False):
                    weather_col1, weather_col2, weather_col3, weather_col4 = st.columns(4)
                    with weather_col1:
                        st.metric("🌡️ Temperature", f"{weather_data['temperature']:.1f}°C")
                    with weather_col2:
                        st.metric("💧 Humidity", f"{weather_data['humidity']:.1f}%")
                    with weather_col3:
                        st.metric("🌧️ Rainfall", f"{weather_data['rainfall']:.1f}mm")
                    with weather_col4:
                        st.metric("📍 Season", current_season)
                
                st.markdown("### 🌱 Soil Information")
                soil_col1, soil_col2, soil_col3 = st.columns(3)
                with soil_col1:
                    st.metric("🧪 pH Level", f"{soil_data['ph']:.1f}")
                with soil_col2:
                    st.metric("💧 Soil Moisture", f"{soil_data['soil_moisture']:.1f}%")
                with soil_col3:
                    st.metric("🌾 Organic Matter", f"{soil_data['organic_matter']:.1f}%")
                
                st.markdown("### 🌾 Suggested Crops for This Season")
                suggested_text = ", ".join(suggested_crops)
                st.info(f"**Recommended crops:** {suggested_text}")
                
                # Store auto-detected values for prediction
                st.session_state.auto_detected_values = {
                    'temperature': weather_data['temperature'],
                    'humidity': weather_data['humidity'],
                    'rainfall': weather_data['rainfall'],
                    'ph': soil_data['ph'],
                    'soil_moisture': soil_data['soil_moisture'],
                    'organic_matter': soil_data['organic_matter'],
                    'location': weather_data['location']
                }
                
                # Store weather data for effects
                st.session_state.current_weather_data = weather_data
                st.session_state.current_season = current_season
                
                st.markdown("---")
                st.info("📌 **Scroll up to the prediction form** and click 'Predict Best Crop' to use these auto-detected values!")
                st.info("🌤️ **Weather effects updated based on current conditions!**")
            else:
                st.error("❌ Could not fetch weather data. Please check the location name and try again.")
    
    st.markdown("---")
    st.markdown("**📌 Manual Entry Option**")
    manual_season = st.selectbox(
        "Select Season Manually:",
        ["Winter ❄️", "Spring 🌱", "Summer ☀️", "Autumn 🍂"],
        key="manual_season"
    )
    
    if st.button("📋 Fill Form for Selected Season", key="manual_season_btn"):
        # Get season-based recommendations
        season_temps = {
            "Winter ❄️": (15.0, "Wheat, Barley, Peas"),
            "Spring 🌱": (22.0, "Rice, Corn, Potatoes"),
            "Summer ☀️": (32.0, "Corn, Soybeans, Sunflower"),
            "Autumn 🍂": (20.0, "Wheat, Chickpea, Mustard")
        }
        
        if manual_season in season_temps:
            temp_val, crops_val = season_temps[manual_season]
            
            # Store seasonal values for prediction
            st.session_state.auto_detected_values = {
                'temperature': temp_val,
                'humidity': 65.0,
                'rainfall': 80.0,
                'ph': 7.0,
                'soil_moisture': 50.0,
                'organic_matter': 2.0,
                'season': manual_season
            }
            
            # Update season for effects
            st.session_state.current_season = manual_season
            st.session_state.current_weather_data = None  # Clear weather data for seasonal mode
            
            st.success(f"✅ Form filled for {manual_season}!")
            st.info(f"**Recommended crops:** {crops_val}")
            st.info("📌 **Scroll up to the prediction form** and click 'Predict Best Crop' to use these seasonal values!")
            st.info("🌤️ **Weather effects updated for selected season!**")

# Floating tip button
st.sidebar.markdown("""
<div class="floating-tip" onclick="alert('Tip: Use accurate soil test results for best predictions!\\nConsider local climate patterns\\nAdvanced parameters help fine-tune recommendations')">
?
</div>
""", unsafe_allow_html=True)

# Main content area with tabs
tab1, tab2, tab3, tab4 = st.tabs(["🌾 Prediction", "📚 History", "📊 Analytics", "💬 Feedback"])

with tab1:
    st.markdown("## 📊 Crop Prediction")

    # Center the predict button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🌟 Predict Best Crop", type="primary", use_container_width=True)

    if predict_button:
        with st.spinner("🔍 Analyzing your farm conditions..."):
            # Use auto-detected values if available, otherwise use sidebar inputs
            prediction_temperature = temperature
            prediction_humidity = humidity
            prediction_rainfall = rainfall
            prediction_ph = ph
            prediction_soil_moisture = soil_moisture
            prediction_organic_matter = organic_matter
            
            if st.session_state.auto_detected_values:
                auto_vals = st.session_state.auto_detected_values
                prediction_temperature = auto_vals.get('temperature', temperature)
                prediction_humidity = auto_vals.get('humidity', humidity)
                prediction_rainfall = auto_vals.get('rainfall', rainfall)
                prediction_ph = auto_vals.get('ph', ph)
                prediction_soil_moisture = auto_vals.get('soil_moisture', soil_moisture)
                prediction_organic_matter = auto_vals.get('organic_matter', organic_matter)
                
                st.info(f"🌍 Using auto-detected weather data from {auto_vals.get('location', 'your location')}")
                st.session_state.auto_detected_values = None  # Clear after use
            
            data = np.array([[N, P, K, prediction_temperature, prediction_humidity, prediction_ph, prediction_rainfall,
                              prediction_soil_moisture, soil_type, sunlight_exposure,
                              wind_speed, co2_concentration, prediction_organic_matter,
                              irrigation_frequency, crop_density, pest_pressure,
                              fertilizer_usage, growth_stage, urban_area_proximity,
                              water_source_type, frost_risk, water_usage_efficiency]])

            data_scaled = scaler.transform(data)
            prediction = model.predict(data_scaled)
            probabilities = model.predict_proba(data_scaled)[0]

            # Get top 3 predictions
            top_indices = np.argsort(probabilities)[::-1][:3]
            crop_labels = model.classes_
            top_crops = [(crop_labels[i], probabilities[i]) for i in top_indices]

            # Store in session state for history and analytics
            prediction_data = {
                'timestamp': datetime.now().isoformat(),
                'input_data': {
                    'N': N, 'P': P, 'K': K, 'temperature': prediction_temperature, 'humidity': prediction_humidity,
                    'ph': prediction_ph, 'rainfall': prediction_rainfall, 'soil_moisture': prediction_soil_moisture,
                    'soil_type': soil_type, 'sunlight_exposure': sunlight_exposure,
                    'wind_speed': wind_speed, 'co2_concentration': co2_concentration,
                    'organic_matter': prediction_organic_matter, 'irrigation_frequency': irrigation_frequency,
                    'crop_density': crop_density, 'pest_pressure': pest_pressure,
                    'fertilizer_usage': fertilizer_usage, 'growth_stage': growth_stage,
                    'urban_area_proximity': urban_area_proximity, 'water_source_type': water_source_type,
                    'frost_risk': frost_risk, 'water_usage_efficiency': water_usage_efficiency
                },
                'prediction': prediction[0],
                'confidence': probabilities[np.argmax(probabilities)],
                'top_crops': top_crops,
                'all_probabilities': dict(zip(crop_labels, probabilities))
            }

            st.session_state.current_prediction = prediction_data
            st.session_state.prediction_history.append(prediction_data)
            save_json_file(HISTORY_FILE, st.session_state.prediction_history)

            # Main prediction result with better styling
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            st.markdown(f"🥇 **Recommended Crop: {prediction[0].title()}**")
            st.markdown(f"Confidence: {probabilities[np.argmax(probabilities)]:.1%}")
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("### 🏆 Top 3 Crop Recommendations")
            # Create a better layout for the top 3 recommendations
            rec_col1, rec_col2, rec_col3 = st.columns(3)
            medals = ["🥇", "🥈", "🥉"]
            colors = ["#FFD700", "#C0C0C0", "#CD7F32"]

            for i, (crop, prob) in enumerate(top_crops):
                with [rec_col1, rec_col2, rec_col3][i]:
                    st.markdown(f"""
                    <div style="background-color: {colors[i]}; padding: 20px; border-radius: 15px; text-align: center; margin: 10px 0; border: 3px solid #fff; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
                        <h2 style="color: #2E8B57; margin: 0; font-size: 2rem;">{medals[i]}</h2>
                        <h3 style="color: #000; margin: 10px 0; font-size: 1.5rem;">{crop.title()}</h3>
                        <p style="color: #333; margin: 0; font-size: 1.2rem; font-weight: bold;">{prob:.1%}</p>
                    </div>
                    """, unsafe_allow_html=True)

            # Crop Care Information with Animations
            st.markdown("### 🌱 Crop Care Guide")
            st.markdown("**Detailed care instructions for your recommended crop:**")
            
            # Get care information for the top recommended crop
            care_info = get_crop_care_info(prediction[0])
            
            # Create animated expandable sections
            col1, col2, col3 = st.columns(3)
            
            with col1:
                with st.expander("🛡️ Pest Control and Pesticides ▶️", expanded=False):
                    st.markdown("""
                    <div style="animation: fadeIn 1s ease-in;">
                        <h4 style="color: #8B0000;">Recommended Pesticides:</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    for pesticide in care_info['pesticides']:
                        st.markdown(f"• {pesticide}")
                    
                    st.markdown("""
                    <div style="margin-top: 15px; animation: pulse 2s infinite;">
                        <p style="color: #FF6347; font-weight: bold;">💡 Always follow local regulations and use pesticides responsibly!</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                with st.expander("🌿 Healthy Growth Tips ▶️", expanded=False):
                    st.markdown("""
                    <div style="animation: fadeIn 1.2s ease-in;">
                        <h4 style="color: #228B22;">Growth Best Practices:</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    for tip in care_info['healthy_growth']:
                        st.markdown(f"• {tip}")
                    
                    st.markdown("""
                    <div style="margin-top: 15px; animation: bounce 1s ease-in-out;">
                        <p style="color: #32CD32; font-weight: bold;">🌱 Consistent care leads to bountiful harvest!</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col3:
                with st.expander("⚡ Growth Enhancers ▶️", expanded=False):
                    st.markdown("""
                    <div style="animation: fadeIn 1.4s ease-in;">
                        <h4 style="color: #FFD700;">Recommended Supplements:</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    for enhancer in care_info['growth_enhancers']:
                        st.markdown(f"• {enhancer}")
                    
                    st.markdown("""
                    <div style="margin-top: 15px; animation: glow 2s ease-in-out infinite alternate;">
                        <p style="color: #FFA500; font-weight: bold;">⚡ Boost your crop's potential with these enhancers!</p>
                    </div>
                    """, unsafe_allow_html=True)

            # Additional CSS animations for the care guide
            st.markdown("""
            <style>
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            @keyframes pulse {
                0% { transform: scale(1); }
                50% { transform: scale(1.05); }
                100% { transform: scale(1); }
            }
            @keyframes bounce {
                0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
                40% { transform: translateY(-10px); }
                60% { transform: translateY(-5px); }
            }
            @keyframes glow {
                from { text-shadow: 0 0 5px #FFA500; }
                to { text-shadow: 0 0 20px #FFA500, 0 0 30px #FFA500; }
            }
            </style>
            """, unsafe_allow_html=True)

            # Additional insights with better layout
            st.markdown("### Farming Insights")
            insight_col1, insight_col2 = st.columns(2)

            with insight_col1:
                st.markdown("""
                <div style="background-color: #e8f5e8; padding: 20px; border-radius: 10px; border-left: 5px solid #2E8B57;">
                    <h4 style="color: #2E8B57; margin-top: 0;">💧 Water Management</h4>
                    <p>Based on your inputs, consider optimizing irrigation for better yield.</p>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("""
                <div style="background-color: #f0f8f0; padding: 20px; border-radius: 10px; border-left: 5px solid #228B22;">
                    <h4 style="color: #228B22; margin-top: 0;">🌱 Soil Health</h4>
                    <p>Monitor pH levels regularly to maintain optimal soil conditions.</p>
                </div>
                """, unsafe_allow_html=True)

            with insight_col2:
                st.markdown("""
                <div style="background-color: #fff3cd; padding: 20px; border-radius: 10px; border-left: 5px solid #856404;">
                    <h4 style="color: #856404; margin-top: 0;">🐛 Pest Control</h4>
                    <p>Low pest pressure detected - maintain preventive measures.</p>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("""
                <div style="background-color: #d1ecf1; padding: 20px; border-radius: 10px; border-left: 5px solid #0c5460;">
                    <h4 style="color: #0c5460; margin-top: 0;">🌞 Sunlight</h4>
                    <p>Ensure adequate sunlight exposure for photosynthesis.</p>
                </div>
                """, unsafe_allow_html=True)

            # Export functionality
            st.markdown("### 📤 Export Results")
            export_col1, export_col2, export_col3 = st.columns(3)

            with export_col1:
                if st.session_state.current_prediction:
                    if FPDF is None:
                        st.warning("PDF export requires the 'fpdf' package. Install it with `pip install fpdf`.")
                    else:
                        pdf_bytes = generate_prediction_pdf(st.session_state.current_prediction)
                        st.download_button(
                            label="📄 Download PDF",
                            data=pdf_bytes,
                            file_name=f"crop_recommendation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )

            with export_col2:
                if st.session_state.current_prediction:
                    csv_data = pd.DataFrame([{
                        'Crop': crop,
                        'Confidence': f"{prob:.1%}",
                        'Rank': i+1
                    } for i, (crop, prob) in enumerate(st.session_state.current_prediction['top_crops'])])
                    csv = csv_data.to_csv(index=False)
                    st.download_button(
                        label="📊 Download CSV",
                        data=csv,
                        file_name=f"crop_recommendations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            with export_col3:
                if st.session_state.current_prediction:
                    json_data = json.dumps(st.session_state.current_prediction, default=str, indent=2)
                    st.download_button(
                        label="📋 Download JSON",
                        data=json_data,
                        file_name=f"crop_recommendations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json",
                        use_container_width=True
                    )

with tab2:
    st.header("📚 Prediction History")
    st.markdown("---")

    if not st.session_state.prediction_history:
        st.info("No prediction history yet. Make some predictions to see them here!")
        st.markdown("""
        <div style="text-align: center; padding: 50px;">
            <h3 style="color: #6c757d;">Your prediction history will appear here</h3>
            <p>Start by making crop recommendations in the Prediction tab.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.success(f"You have {len(st.session_state.prediction_history)} prediction(s) in your history.")

        # Display history in reverse chronological order (newest first)
        for i, prediction in enumerate(reversed(st.session_state.prediction_history)):
            pred_timestamp = prediction.get('timestamp')
            try:
                pred_ts = datetime.fromisoformat(pred_timestamp) if isinstance(pred_timestamp, str) else pred_timestamp
            except Exception:
                pred_ts = pred_timestamp
            formatted_ts = pred_ts.strftime('%Y-%m-%d %H:%M:%S') if hasattr(pred_ts, 'strftime') else str(pred_ts)
            file_ts = pred_ts.strftime('%Y%m%d_%H%M%S') if hasattr(pred_ts, 'strftime') else str(pred_ts).replace(' ', '_').replace(':', '')

            with st.expander(f"Prediction #{len(st.session_state.prediction_history)-i} - {formatted_ts}"):
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown("**Top Recommended Crops:**")
                    for rank, (crop, prob) in enumerate(prediction['top_crops'], 1):
                        st.markdown(f"{rank}. **{crop}** ({prob:.1%} confidence)")

                with col2:
                    st.markdown("**Input Parameters:**")
                    params = prediction['input_data']
                    st.markdown(f"• Nitrogen: {params['N']}")
                    st.markdown(f"• Phosphorus: {params['P']}")
                    st.markdown(f"• Potassium: {params['K']}")
                    st.markdown(f"• Temperature: {params['temperature']}°C")
                    st.markdown(f"• Humidity: {params['humidity']}%")
                    st.markdown(f"• pH: {params['ph']}")
                    st.markdown(f"• Rainfall: {params['rainfall']}mm")

                # Export individual prediction
                st.markdown("---")
                hist_col1, hist_col2 = st.columns(2)
                with hist_col1:
                    csv_data = pd.DataFrame([{
                        'Crop': crop,
                        'Confidence': f"{prob:.1%}",
                        'Rank': rank
                    } for rank, (crop, prob) in enumerate(prediction['top_crops'], 1)])
                    csv = csv_data.to_csv(index=False)
                    st.download_button(
                        label="📊 Download CSV",
                        data=csv,
                        file_name=f"prediction_{len(st.session_state.prediction_history)-i}_{file_ts}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                with hist_col2:
                    json_data = json.dumps(prediction, default=str, indent=2)
                    st.download_button(
                        label="📋 Download JSON",
                        data=json_data,
                        file_name=f"prediction_{len(st.session_state.prediction_history)-i}_{file_ts}.json",
                        mime="application/json",
                        use_container_width=True
                    )

        # Clear history button
        st.markdown("---")
        if st.button("🗑️ Clear History", type="secondary"):
            st.session_state.prediction_history = []
            st.success("Prediction history cleared!")
            st.rerun()

with tab3:
    st.header("📊 Analytics & Insights")
    st.markdown("---")

    if not st.session_state.prediction_history:
        st.info("No data available for analytics. Make some predictions first!")
        st.markdown("""
        <div style="text-align: center; padding: 50px;">
            <h3 style="color: #6c757d;">Analytics will appear here</h3>
            <p>Generate crop predictions to see charts and insights.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Prepare data for visualization
        history_df = pd.DataFrame([
            {
                'timestamp': pred['timestamp'],
                'top_crop': pred['top_crops'][0][0],
                'confidence': pred['top_crops'][0][1],
                'N': pred['input_data']['N'],
                'P': pred['input_data']['P'],
                'K': pred['input_data']['K'],
                'temperature': pred['input_data']['temperature'],
                'humidity': pred['input_data']['humidity'],
                'ph': pred['input_data']['ph'],
                'rainfall': pred['input_data']['rainfall']
            }
            for pred in st.session_state.prediction_history
        ])

        # Analytics sections - Enhanced with 3D graphs
        analytics_tabs = st.tabs(["📈 Trends", "🌾 Crop Distribution", "🌡️ Environmental 3D", "📊 NPK Analysis"])

        with analytics_tabs[0]:  # Trends - Enhanced with Line & Bar
            st.subheader("🔢 Prediction Trends Over Time")

            if len(history_df) > 1:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    # Enhanced line chart with markers
                    fig_trend = px.line(history_df, x='timestamp', y='confidence',
                                      title='🚀 Prediction Confidence Trend',
                                      markers=True, 
                                      line_shape='spline')
                    fig_trend.update_layout(
                        height=400,
                        hovermode='x unified',
                        template='plotly_white',
                        plot_bgcolor='rgba(240,248,240,0.5)',
                        paper_bgcolor='rgba(255,255,255,0.9)',
                        font=dict(family='Poppins', size=12, color='#2E8B57')
                    )
                    fig_trend.update_traces(line=dict(color='#2E8B57', width=3),
                                          marker=dict(size=8, color='#32CD32'))
                    st.plotly_chart(fig_trend, use_container_width=True)

                with col2:
                    avg_confidence = history_df['confidence'].mean()
                    max_confidence = history_df['confidence'].max()
                    min_confidence = history_df['confidence'].min()
                    st.metric("📊 Avg Confidence", f"{avg_confidence:.1%}", delta=f"{(max_confidence-min_confidence):.1%}")
                    st.metric("🔝 Best Score", f"{max_confidence:.1%}")
                    st.metric("📉 Lowest Score", f"{min_confidence:.1%}")
            else:
                st.info("📌 Need more predictions to show trends. Make additional predictions!")

        with analytics_tabs[1]:  # Crop Distribution - Enhanced with Bar Chart
            st.subheader("🌾 Crop Recommendation Distribution")

            crop_counts = history_df['top_crop'].value_counts()
            
            col1, col2 = st.columns([1.2, 1])
            
            with col1:
                # Enhanced bar chart
                fig_bar = px.bar(
                    x=crop_counts.index, 
                    y=crop_counts.values,
                    title='📊 Crop Recommendations Count',
                    labels={'x': 'Crop', 'y': 'Count'},
                    color=crop_counts.values,
                    color_continuous_scale='Viridis'
                )
                fig_bar.update_layout(
                    height=400,
                    template='plotly_white',
                    plot_bgcolor='rgba(240,248,240,0.5)',
                    showlegend=False,
                    font=dict(family='Poppins', size=12, color='#2E8B57')
                )
                fig_bar.update_traces(marker=dict(line=dict(color='#2E8B57', width=2)))
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with col2:
                # Pie chart
                fig_pie = px.pie(
                    values=crop_counts.values, 
                    names=crop_counts.index,
                    title='🥧 Distribution %',
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig_pie.update_layout(height=400, font=dict(family='Poppins', size=11, color='#2E8B57'))
                st.plotly_chart(fig_pie, use_container_width=True)

            # Top crops table
            st.markdown("### 🏆 Top Recommended Crops")
            top_crops_df = pd.DataFrame({
                'Crop': crop_counts.index,
                'Recommendations': crop_counts.values,
                'Percentage': (crop_counts.values / len(history_df) * 100).round(1)
            })
            st.dataframe(top_crops_df, use_container_width=True)

        with analytics_tabs[2]:  # Environmental Factors - 3D
            st.subheader("🌡️ 3D Environmental Analysis")

            # 3D Scatter plot: Temperature, Humidity, Rainfall vs Confidence
            fig_3d = go.Figure(data=[go.Scatter3d(
                x=history_df['temperature'],
                y=history_df['humidity'],
                z=history_df['rainfall'],
                mode='markers',
                marker=dict(
                    size=8,
                    color=history_df['confidence'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Confidence"),
                    line=dict(color='#2E8B57', width=1)
                ),
                text=[f"Confidence: {c:.1%}" for c in history_df['confidence']],
                hoverinfo='text'
            )])
            
            fig_3d.update_layout(
                title='🎯 3D Environment Space (Temperature × Humidity × Rainfall)',
                scene=dict(
                    xaxis_title='Temperature (°C)',
                    yaxis_title='Humidity (%)',
                    zaxis_title='Rainfall (mm)',
                    bgcolor='rgba(240,248,240,0.9)'
                ),
                height=500,
                font=dict(family='Poppins', size=12, color='#2E8B57'),
                paper_bgcolor='rgba(255,255,255,0.9)'
            )
            st.plotly_chart(fig_3d, use_container_width=True)

            # Additional 2D scatter plots with trend
            param_cols = st.columns(2)
            params_to_plot = [('temperature', 'Temperature (°C)'), 
                            ('humidity', 'Humidity (%)'),
                            ('ph', 'pH Level'),
                            ('rainfall', 'Rainfall (mm)')]

            for i, (param, label) in enumerate(params_to_plot):
                with param_cols[i % 2]:
                    try:
                        fig_scatter = px.scatter(history_df, x=param, y='confidence',
                                               title=f'📈 Confidence vs {label}',
                                               labels={param: label, 'confidence': 'Confidence'},
                                               trendline="ols",
                                               trendline_color_override="#FF6B6B")
                    except:
                        fig_scatter = px.scatter(history_df, x=param, y='confidence',
                                               title=f'📈 Confidence vs {label}',
                                               labels={param: label, 'confidence': 'Confidence'})
                    
                    fig_scatter.update_layout(
                        height=300,
                        template='plotly_white',
                        plot_bgcolor='rgba(240,248,240,0.5)',
                        font=dict(family='Poppins', size=11, color='#2E8B57')
                    )
                    fig_scatter.update_traces(marker=dict(size=8, color='#2E8B57', line=dict(color='white', width=1)))
                    st.plotly_chart(fig_scatter, use_container_width=True)

        with analytics_tabs[3]:  # NPK Analysis
            st.subheader("🧪 NPK Nutrients 3D Analysis")

            # 3D NPK scatter
            fig_npk_3d = go.Figure(data=[go.Scatter3d(
                x=history_df['N'],
                y=history_df['P'],
                z=history_df['K'],
                mode='markers+lines',
                marker=dict(
                    size=10,
                    color=history_df['confidence'],
                    colorscale='Plasma',
                    showscale=True,
                    colorbar=dict(title="Confidence"),
                    line=dict(color='#228B22', width=2)
                ),
                text=history_df['top_crop'],
                hovertemplate='<b>%{text}</b><br>N: %{x}<br>P: %{y}<br>K: %{z}<extra></extra>'
            )])
            
            fig_npk_3d.update_layout(
                title='🌱 3D NPK Space (Nitrogen × Phosphorus × Potassium)',
                scene=dict(
                    xaxis_title='Nitrogen (kg/ha)',
                    yaxis_title='Phosphorus (kg/ha)',
                    zaxis_title='Potassium (kg/ha)',
                    bgcolor='rgba(240,248,240,0.9)'
                ),
                height=500,
                font=dict(family='Poppins', size=12, color='#228B22'),
                paper_bgcolor='rgba(255,255,255,0.9)'
            )
            st.plotly_chart(fig_npk_3d, use_container_width=True)

            # NPK bar charts
            npk_cols = st.columns(3)
            nutrients = [('N', 'Nitrogen'), ('P', 'Phosphorus'), ('K', 'Potassium')]
            
            for col, (nutrient, label) in zip(npk_cols, nutrients):
                with col:
                    fig_npk_bar = px.bar(
                        y=history_df[nutrient],
                        title=f'📊 {label} Distribution',
                        labels={'y': f'{label} (kg/ha)', 'index': 'Prediction'},
                        color=history_df[nutrient],
                        color_continuous_scale='RdYlGn'
                    )
                    fig_npk_bar.update_layout(
                        height=300,
                        template='plotly_white',
                        plot_bgcolor='rgba(240,248,240,0.5)',
                        showlegend=False,
                        font=dict(family='Poppins', size=10, color='#2E8B57')
                    )
                    st.plotly_chart(fig_npk_bar, use_container_width=True)

            # Correlation heatmap
            st.markdown("### 🔥 Parameter Correlations Heatmap")
            corr_params = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'confidence']
            corr_matrix = history_df[corr_params].corr()

            fig_heatmap = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                title='🔥 Full Correlation Matrix',
                color_continuous_scale='RdBu',
                zmin=-1, zmax=1
            )
            fig_heatmap.update_layout(
                height=500,
                font=dict(family='Poppins', size=11, color='#2E8B57'),
                paper_bgcolor='rgba(255,255,255,0.9)'
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)

with tab4:
    st.header("💬 User Feedback")
    st.markdown("---")

    st.markdown("Help us improve! Share your feedback about the crop recommendations.")

    with st.form("feedback_form"):
        st.subheader("Rate Your Experience")

        rating = st.slider("How satisfied are you with the recommendations?", 1, 5, 3,
                          help="1 = Not satisfied, 5 = Very satisfied")

        feedback_type = st.selectbox("Feedback Type",
                                   ["General Feedback", "Bug Report", "Feature Request", "Accuracy Issue"])

        name = st.text_input("Your Name (optional)")
        email = st.text_input("Email (optional)", help="We'll only use this to follow up if needed")

        comments = st.text_area("Comments", height=100,
                              placeholder="Tell us what you think... What worked well? What could be improved?")

        # Additional context if they have recent predictions
        if st.session_state.current_prediction:
            st.markdown("**Recent Prediction Context:**")
            recent_crop = st.session_state.current_prediction['prediction']
            st.info(f"Your last recommended crop was: **{recent_crop.title()}**")

            prediction_helpful = st.radio("Was this recommendation helpful?",
                                        ["Yes", "Somewhat", "No", "Not sure"])

        submitted = st.form_submit_button("📤 Submit Feedback", type="primary")

        if submitted:
            feedback_data = {
                'timestamp': datetime.now().isoformat(),
                'rating': rating,
                'feedback_type': feedback_type,
                'name': name or "Anonymous",
                'email': email or "",
                'comments': comments,
                'recent_prediction': st.session_state.current_prediction['prediction'] if st.session_state.current_prediction else None,
                'prediction_helpful': prediction_helpful if st.session_state.current_prediction else None
            }

            st.session_state.feedback_data.append(feedback_data)
            save_json_file(FEEDBACK_FILE, st.session_state.feedback_data)

            st.success("Thank you for your feedback! 🎉")
            st.balloons()

            # Show summary
            st.markdown("### Feedback Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rating", f"{rating}/5 ⭐")
            with col2:
                st.metric("Type", feedback_type)
            with col3:
                st.metric("Total Feedback", len(st.session_state.feedback_data))

    # Display previous feedback
    if st.session_state.feedback_data:
        st.markdown("---")
        st.subheader("Previous Feedback")

        for i, feedback in enumerate(reversed(st.session_state.feedback_data[-5:])):  # Show last 5
            fb_timestamp = feedback.get('timestamp')
            try:
                fb_ts = datetime.fromisoformat(fb_timestamp) if isinstance(fb_timestamp, str) else fb_timestamp
            except Exception:
                fb_ts = fb_timestamp
            formatted_fb_ts = fb_ts.strftime('%Y-%m-%d %H:%M') if hasattr(fb_ts, 'strftime') else str(fb_ts)
            with st.expander(f"Feedback #{len(st.session_state.feedback_data)-i} - {formatted_fb_ts}"):
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.markdown(f"**Rating:** {feedback['rating']}/5 ⭐")
                    st.markdown(f"**Type:** {feedback['feedback_type']}")
                    if feedback['name'] != "Anonymous":
                        st.markdown(f"**From:** {feedback['name']}")
                with col2:
                    if feedback['comments']:
                        st.markdown(f"**Comments:** {feedback['comments']}")
                    if feedback.get('prediction_helpful'):
                        st.markdown(f"**Prediction helpful:** {feedback['prediction_helpful']}")

        if len(st.session_state.feedback_data) > 5:
            st.info(f"Showing last 5 of {len(st.session_state.feedback_data)} feedback entries.")

st.markdown("---")
st.markdown("*Disclaimer: This is an AI&ML-powered recommendation. Consult local agricultural experts for final decisions.*")