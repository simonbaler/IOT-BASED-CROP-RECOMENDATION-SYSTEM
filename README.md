# 🌾 Crop Recommendation System

An AI-powered web application that recommends the best crops to plant based on soil and environmental conditions using machine learning.

## ✨ Features

- **Smart Crop Prediction**: Uses KNN machine learning model trained on agricultural data
- **Comprehensive Input Parameters**: Considers 22+ factors including soil nutrients, weather conditions, and farming practices
- **Top 3 Recommendations**: Shows the best crop with confidence scores and alternative options
- **Beautiful UI**: Modern, responsive interface with intuitive sidebar inputs
- **Real-time Insights**: Provides farming tips based on input conditions

## 🚀 Live Demo

The app is running at: [http://localhost:8503](http://localhost:8503)

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Backend**: Python
- **ML**: Scikit-learn (KNN Classifier)
- **Data**: Pandas, NumPy

## 📊 Input Parameters

### Basic Soil Nutrients
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)

### Environmental Conditions
- Temperature (°C)
- Humidity (%)
- pH Level
- Rainfall (mm)

### Advanced Factors
- Soil Moisture (%)
- Soil Type (Sandy/Loamy/Clay)
- Sunlight Exposure (hours/day)
- Wind Speed (km/h)
- CO2 Concentration (ppm)
- Organic Matter (%)
- Irrigation Frequency
- Crop Density (plants/m²)
- Pest Pressure
- Fertilizer Usage (kg/ha)
- Growth Stage
- Urban Area Proximity (km)
- Water Source Type
- Frost Risk
- Water Usage Efficiency (%)

## 🎯 How It Works

1. **Data Collection**: Trained on comprehensive agricultural dataset
2. **Feature Engineering**: Standardizes input parameters
3. **Prediction**: KNN algorithm finds similar conditions from training data
4. **Recommendations**: Returns top 3 crop suggestions with confidence scores

## 🏗️ Project Structure

```
├── app.py                 # Main Streamlit application
├── main.py               # Model training script
├── model.pkl            # Trained KNN model
├── scaler.pkl           # Feature scaler
├── Crop_recommendationV2.csv  # Training dataset
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd IOT-BASED
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.
```0

4. Open your browser to `http://localhost:8502`

## 🔧 Model Training

To retrain the model with new data:

```bash
python main.py
```

This will:
- Load the CSV dataset
- Preprocess features
- Train KNN classifier
- Save model and scaler

## 📈 Model Performance

- **Algorithm**: K-Nearest Neighbors
- **Distance Metric**: Euclidean
- **Neighbors**: 5
- **Features**: 22 standardized parameters

## 🎨 UI Enhancements

The application features a modern, attractive interface with:

- **Custom CSS Styling**: Professional green theme with custom fonts and colors
- **Organized Sidebar**: Grouped input parameters with logical sections and expanders
- **Interactive Elements**: Large, well-styled sliders and select boxes with proper spacing
- **Expandable Sections**: Advanced parameters in collapsible sections to reduce clutter
- **Visual Hierarchy**: Large, centered title with emojis and descriptive subtitles
- **Enhanced Inputs**: Bigger input fields with improved padding and border radius
- **Better Layout**: Perfect alignment with columns and proper spacing throughout
- **Visual Feedback**: Loading spinners, success messages, and metrics with medal emojis
- **Responsive Design**: Optimized layout for different screen sizes
- **Color-Coded Insights**: Farming tips with color-coded information boxes

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## ⚠️ Disclaimer

This application provides py AI-powered recommendations based on historical data. Always consult local agricultural experts and consider additional factors like market conditions, local climate variations, and personal farming experience before making final decisions.

---

Built with ❤️ using Streamlit and Machine Learning