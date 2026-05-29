#!/bin/bash
echo "Starting Car Price Prediction System..."
echo ""
echo "1. Checking if models are trained..."
if [ ! -f "car_price_models.pkl" ]; then
    echo "Models not found. Training models first..."
    python train_model.py
    echo ""
fi

echo "2. Starting Streamlit app..."
echo ""
echo "The app will open in your browser at: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the application"
echo ""
streamlit run streamlit_app.py
