import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# Set page config with a premium title and layout
st.set_page_config(
    page_title="AutoValuate | Premium Resale Valuation Suite",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling rules injected directly
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

/* Global style overrides */
html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: #0B0B15 !important;
    color: #F3F4F6 !important;
}

/* Hide default white top header in Streamlit */
header, [data-testid="stHeader"] {
    background-color: transparent !important;
}
[data-testid="stDecoration"] {
    background-image: none !important;
    background-color: transparent !important;
    height: 0px !important;
}

/* Custom scrollbar */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #0B0B15;
}
::-webkit-scrollbar-thumb {
    background: rgba(124, 58, 237, 0.3);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(124, 58, 237, 0.6);
}

/* Sidebar styling overrides */
[data-testid="stSidebar"] {
    background-color: #0E0E1B !important;
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}

[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #F3F4F6 !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700;
}

/* Custom styles for selectbox and slider elements inside sidebar */
div[data-testid="stWidgetLabel"] p {
    color: #9CA3AF !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.4rem !important;
}

/* Glassmorphism card container */
.glass-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-radius: 16px;
    padding: 1.8rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

.glass-card:hover {
    border-color: rgba(124, 58, 237, 0.35);
    box-shadow: 0 12px 40px 0 rgba(124, 58, 237, 0.08);
    transform: translateY(-2px);
}

/* Glowing prediction card */
.glow-card {
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.85) 0%, rgba(219, 39, 119, 0.85) 100%);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    box-shadow: 0 12px 40px 0 rgba(124, 58, 237, 0.35);
    margin-bottom: 1.8rem;
    transition: all 0.3s ease;
}

.glow-card:hover {
    box-shadow: 0 16px 50px 0 rgba(124, 58, 237, 0.5);
    transform: scale(1.01);
}

.glow-card h1 {
    font-family: 'Outfit', sans-serif !important;
    font-size: 3.5rem !important;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    margin: 0.5rem 0 !important;
    text-shadow: 0 0 25px rgba(255, 255, 255, 0.4);
    letter-spacing: -0.02em;
}

.glow-card p {
    font-size: 1.1rem;
    color: rgba(255, 255, 255, 0.9);
    margin: 0;
}

/* Premium metric display */
.premium-metric {
    text-align: center;
    padding: 1.2rem;
    background: rgba(255, 255, 255, 0.015);
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.03);
    transition: all 0.2s ease;
}

.premium-metric:hover {
    background: rgba(255, 255, 255, 0.03);
    border-color: rgba(255, 255, 255, 0.08);
}

.premium-metric h4 {
    margin: 0 0 0.5rem 0 !important;
    color: #9CA3AF !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.premium-metric p {
    margin: 0 !important;
    color: #FFFFFF !important;
    font-size: 1.35rem !important;
    font-weight: 800;
    font-family: 'Outfit', sans-serif;
}

/* Highlight badges */
.badge {
    display: inline-block;
    padding: 0.35rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 0.25rem;
    backdrop-filter: blur(4px);
}

.badge-purple {
    background: rgba(139, 92, 246, 0.15);
    color: #C084FC;
    border: 1px solid rgba(139, 92, 246, 0.3);
}

/* Custom styled dropdown selectbox */
div[data-baseweb="select"] {
    background-color: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 10px !important;
    transition: all 0.3s ease;
}

div[data-baseweb="select"]:hover {
    border-color: rgba(124, 58, 237, 0.5) !important;
}

div[role="listbox"] {
    background-color: #0E0E1B !important;
}

/* Custom tabs styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.75rem;
    background-color: rgba(255, 255, 255, 0.015);
    padding: 0.4rem;
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.04);
}

.stTabs [data-baseweb="tab"] {
    height: 48px;
    white-space: pre-wrap;
    background-color: transparent !important;
    border-radius: 10px;
    color: #9CA3AF !important;
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    border: none !important;
    transition: all 0.3s ease;
    padding: 0 1.2rem;
}

.stTabs [aria-selected="true"] {
    background: rgba(124, 58, 237, 0.18) !important;
    color: #C084FC !important;
    border: 1px solid rgba(124, 58, 237, 0.35) !important;
    box-shadow: 0 4px 12px rgba(124, 58, 237, 0.05);
}

/* Sidebar Custom Button */
div.stButton > button:first-child {
    background: linear-gradient(90deg, #7C3AED 0%, #DB2777 100%) !important;
    color: #FFFFFF !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.85rem 2rem !important;
    border-radius: 12px !important;
    border: none !important;
    box-shadow: 0 4px 20px rgba(124, 58, 237, 0.4) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    width: 100% !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

div.stButton > button:first-child:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.6) !important;
    border: none !important;
}

/* Style all download buttons in Streamlit to match the premium theme */
div[data-testid="stDownloadButton"] > button {
    background: linear-gradient(90deg, #10B981 0%, #059669 100%) !important;
    color: #FFFFFF !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.85rem 2rem !important;
    border-radius: 12px !important;
    border: none !important;
    box-shadow: 0 4px 20px rgba(16, 185, 129, 0.35) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    width: 100% !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

div[data-testid="stDownloadButton"] > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 8px 25px rgba(16, 185, 129, 0.55) !important;
    border: none !important;
}

/* Beautiful custom HTML comparison table */
.premium-table {
    width: 100%;
    border-collapse: collapse;
    background: rgba(255, 255, 255, 0.015);
    border: 1px solid rgba(255, 255, 255, 0.04);
    border-radius: 12px;
    overflow: hidden;
    margin-top: 1rem;
}

.premium-table th {
    background: rgba(124, 58, 237, 0.12);
    border-bottom: 1px solid rgba(124, 58, 237, 0.25);
    padding: 1rem;
    text-align: left;
    color: #C084FC;
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.premium-table td {
    padding: 1.1rem 1rem;
    text-align: left;
    color: #E5E7EB;
    border-bottom: 1px solid rgba(255, 255, 255, 0.03);
    font-size: 0.95rem;
}

.premium-table tr:last-child td {
    border-bottom: none;
}

.premium-table tr:hover {
    background: rgba(255, 255, 255, 0.02);
}

</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_models_and_data():
    """Load trained models and preprocessing configurations"""
    try:
        models = joblib.load('car_price_models.pkl')
        feature_columns = joblib.load('feature_columns.pkl')
        sample_data = joblib.load('sample_data.pkl')
        return models, feature_columns, sample_data
    except FileNotFoundError:
        st.error("Model files not found. Please run train_model.py first.")
        return None, None, None

@st.cache_data
def load_raw_dataset():
    """Load raw dataset for dynamic calculations and real visualizations"""
    try:
        df = pd.read_csv('cardekho_dataset.csv')
        # derive manufacturing year from current year and vehicle_age
        df['year'] = datetime.now().year - df['vehicle_age']
        return df
    except Exception:
        return None

def create_input_features(brand, year, fuel_type, transmission_type, seller_type, 
                         km_driven, engine, max_power, mileage, seats, feature_columns, model=None, future_offset=0):
    """Create input feature DataFrame matching preprocessed columns with optional future offset"""
    # Dynamic future offset for forecasting projections
    vehicle_age = (datetime.now().year + future_offset) - year
    proj_km = km_driven + (future_offset * 10000) # Assume 10k km per year
    # safe division for power to engine ratio
    try:
        power_to_engine_ratio = max_power / engine if engine and engine != 0 else 0.0
    except Exception:
        power_to_engine_ratio = 0.0
    
    # Base numeric features
    input_data = {
        'vehicle_age': vehicle_age,
        'km_driven': proj_km,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
        'year': year,
        'power_to_engine_ratio': power_to_engine_ratio
    }
    
    # Fill remaining columns with 0 (one-hot columns)
    for col in feature_columns:
        if col not in input_data:
            input_data[col] = 0
            
    # Set chosen categorical features to 1
    brand_col = f'brand_{brand}'
    fuel_col = f'fuel_type_{fuel_type}'
    transmission_col = f'transmission_type_{transmission_type}'
    seller_col = f'seller_type_{seller_type}'
    
    if brand_col in input_data:
        input_data[brand_col] = 1
    if fuel_col in input_data:
        input_data[fuel_col] = 1
    if transmission_col in input_data:
        input_data[transmission_col] = 1
    if seller_col in input_data:
        input_data[seller_col] = 1
        
    if model is not None:
        model_col = f'model_{model}'
        if model_col in input_data:
            input_data[model_col] = 1
            
    # Reindex to match trained columns perfectly
    input_df = pd.DataFrame([input_data])
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)
    
    return input_df

def predict_price(input_df, models, model_choice):
    """Predict car price with non-negativity constraint"""
    if model_choice == 'XGBoost':
        prediction = models['xgboost'].predict(input_df)[0]
    else:  # Ridge Regression
        input_scaled = models['scaler'].transform(input_df)
        prediction = models['ridge'].predict(input_scaled)[0]
    return max(0, float(prediction))

def find_similar_listings(brand, fuel_type, year, km_driven, max_power, raw_df, num_listings=3):
    """Query dataset to find closest matching listed cars"""
    if raw_df is None:
        return None
    # Filter by brand first to keep listings highly relevant
    matching_df = raw_df[raw_df['brand'] == brand]
    if len(matching_df) == 0:
        matching_df = raw_df
        
    # Calculate a distance metric (similarity score)
    year_diff = (matching_df['year'] - year).abs()
    km_diff = (matching_df['km_driven'] - km_driven).abs() / 100000.0
    power_diff = (matching_df['max_power'] - max_power).abs() / 100.0
    
    distance = year_diff * 4.0 + km_diff * 2.0 + power_diff * 1.5
    
    closest_indices = distance.nsmallest(num_listings).index
    return matching_df.loc[closest_indices]

def main():
    # Load all models and cached dataset
    models, feature_columns, sample_data = load_models_and_data()
    raw_df = load_raw_dataset()
    
    if models is None or sample_data is None:
        st.stop()
        
    # Main Header Dashboard
    st.markdown("""
    <div style='padding: 1.5rem 0; margin-bottom: 2rem; border-bottom: 1px solid rgba(255,255,255,0.05);'>
        <span class="badge badge-purple">AI-Powered Valuation Engine</span>
        <h1 style='font-family: "Outfit", sans-serif; font-size: 3rem; font-weight: 800; margin: 0.5rem 0 0.2rem 0; background: linear-gradient(90deg, #FFFFFF 0%, #C084FC 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>AutoValuate Pro</h1>
        <p style='color: #9CA3AF; font-size: 1.1rem; margin: 0;'>Enterprise Grade Automotive Resale Estimation Platform</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar Setup
    st.sidebar.markdown("<h2 style='text-align: center; margin-bottom: 1.5rem;'>⚡ Parameters</h2>", unsafe_allow_html=True)
    
    brand = st.sidebar.selectbox("Car Brand", sample_data['brands'])
    
    # Dynamic model extraction from the loaded CarDekho dataset
    if raw_df is not None:
        models_for_brand = sorted(raw_df[raw_df['brand'] == brand]['model'].unique())
    else:
        models_for_brand = []
        
    model = st.sidebar.selectbox("Specific Model", models_for_brand if models_for_brand else ['N/A'])
    
    year = st.sidebar.slider("Manufacturing Year", 
                             min_value=sample_data['year_range'][0],
                             max_value=sample_data['year_range'][1],
                             value=2021)
                             
    fuel_types = sample_data['fuel_types']
    fuel_default = fuel_types.index('Petrol') if 'Petrol' in fuel_types else 0
    fuel_type = st.sidebar.selectbox("Fuel Type", fuel_types, index=fuel_default)
    
    transmissions = sample_data['transmission_types']
    trans_default = transmissions.index('Manual') if 'Manual' in transmissions else 0
    transmission_type = st.sidebar.selectbox("Transmission", transmissions, index=trans_default)
    
    sellers = sample_data['seller_types']
    seller_default = sellers.index('Individual') if 'Individual' in sellers else 0
    seller_type = st.sidebar.selectbox("Seller Profile", sellers, index=seller_default)
    
    km_driven = st.sidebar.slider("Kilometer Counter", 
                                  min_value=sample_data['km_range'][0],
                                  max_value=min(200000, sample_data['km_range'][1]),
                                  value=35000,
                                  step=1000)
                                  
    engine = st.sidebar.slider("Engine Capacity (CC)", 
                               min_value=sample_data['engine_range'][0],
                               max_value=sample_data['engine_range'][1],
                               value=1497)
                               
    max_power = st.sidebar.slider("Engine Power (BHP)", 
                                  min_value=sample_data['power_range'][0],
                                  max_value=sample_data['power_range'][1],
                                  value=115.0)
                                  
    mileage = st.sidebar.slider("Fuel Efficiency (KM/L)", 
                                min_value=sample_data['mileage_range'][0],
                                max_value=sample_data['mileage_range'][1],
                                value=18.0)
                                
    seats = st.sidebar.selectbox("Seat Arrangement", 
                                 range(sample_data['seats_range'][0], sample_data['seats_range'][1] + 1),
                                 index=(5 - sample_data['seats_range'][0]) if 5 in range(sample_data['seats_range'][0], sample_data['seats_range'][1] + 1) else 0)
                                 
    # CRITICAL ADVANCED PRACTICAL FEATURE: Real-world Condition Adjustments
    st.sidebar.markdown("---")
    st.sidebar.markdown("<h3 style='font-family: Outfit, sans-serif; font-size:1.1rem; margin-top:0;'>🔧 Condition & History</h3>", unsafe_allow_html=True)
    body_condition = st.sidebar.selectbox("Body & Paint Finish", ["Excellent (Spotless)", "Good (Minor Blemishes)", "Fair (Scratches & Dents)", "Poor (Repairs Needed)"])
    mech_condition = st.sidebar.selectbox("Mechanical Condition", ["Pristine / Like New", "Healthy / Regular Wear", "Fair / High Wear", "Repairs Needed"])
    service_history = st.sidebar.selectbox("Maintenance Records", ["Full Authorized Dealer Logbook", "Partial Servicing Records", "No Records / Self-Maintained"])

    model_choice = st.sidebar.selectbox("ML Prediction Engine", ['XGBoost', 'Ridge Regression'], index=0)
    
    # Prediction trigger
    predict_clicked = st.sidebar.button("⚡ VALUATE VEHICLE")
    
    # Dynamic content layout
    col1, col2 = st.columns([13, 7])
    
    if predict_clicked:
        # 1. Feature DF construction
        input_df = create_input_features(
            brand, year, fuel_type, transmission_type, seller_type,
            km_driven, engine, max_power, mileage, seats, feature_columns, model=model
        )
        
        # 2. Call ML Engine prediction
        base_predicted_price = predict_price(input_df, models, model_choice)
        
        # 3. Apply dynamic condition multipliers based on real used-car market logic
        body_multipliers = {"Excellent (Spotless)": 1.05, "Good (Minor Blemishes)": 1.0, "Fair (Scratches & Dents)": 0.90, "Poor (Repairs Needed)": 0.80}
        mech_multipliers = {"Pristine / Like New": 1.05, "Healthy / Regular Wear": 1.0, "Fair / High Wear": 0.88, "Repairs Needed": 0.72}
        service_multipliers = {"Full Authorized Dealer Logbook": 1.08, "Partial Servicing Records": 1.0, "No Records / Self-Maintained": 0.88}
        
        overall_modifier = body_multipliers[body_condition] * mech_multipliers[mech_condition] * service_multipliers[service_history]
        predicted_price = base_predicted_price * overall_modifier
        
        # 4. Calculate Practical Valuation Spectrums
        dealer_buy_price = predicted_price * 0.88  # Instant trade-in floor value
        dealer_sell_price = predicted_price * 1.10 # Showroom retail value
        
        # 5. Dynamic stats calculations from raw dataset
        market_avg = 0.0
        market_min = 0.0
        market_max = 0.0
        similar_count = 0
        
        if raw_df is not None:
            similar_mask = (raw_df['brand'] == brand) & (raw_df['fuel_type'] == fuel_type)
            similar_cars = raw_df[similar_mask]
            similar_count = len(similar_cars)
            
            if similar_count > 0:
                market_avg = similar_cars['selling_price'].mean()
                market_min = similar_cars['selling_price'].min()
                market_max = similar_cars['selling_price'].max()
            else:
                brand_cars = raw_df[raw_df['brand'] == brand]
                similar_count = len(brand_cars)
                if similar_count > 0:
                    market_avg = brand_cars['selling_price'].mean()
                    market_min = brand_cars['selling_price'].min()
                    market_max = brand_cars['selling_price'].max()
                else:
                    market_avg = predicted_price * 0.95
                    market_min = predicted_price * 0.6
                    market_max = predicted_price * 1.5
                    
        # Calculate Intelligent Profiling Badges dynamically
        badges = []
        if mileage >= 20.0 or fuel_type in ['CNG', 'Electric', 'LPG']:
            badges.append('<span class="badge" style="background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3);">🌱 Ultra Eco-Friendly</span>')
        if max_power >= 120.0 or brand in ['BMW', 'Mercedes-Benz', 'Audi', 'Jaguar', 'Porsche', 'Bentley', 'Ferrari', 'Rolls-Royce']:
            badges.append('<span class="badge" style="background: rgba(139, 92, 246, 0.15); color: #C084FC; border: 1px solid rgba(139, 92, 246, 0.3);">🏎️ High Performance</span>')
        if brand in ['Maruti', 'Hyundai', 'Toyota', 'Honda'] and year >= 2021 and km_driven <= 40000:
            badges.append('<span class="badge" style="background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.3);">🔥 Hot Seller / High Demand</span>')
        if seats >= 7:
            badges.append('<span class="badge" style="background: rgba(59, 130, 246, 0.15); color: #60A5FA; border: 1px solid rgba(59, 130, 246, 0.3);">👨‍👩‍👧‍👦 Spacious Tourer</span>')
        if year <= 2015:
            badges.append('<span class="badge" style="background: rgba(239, 68, 68, 0.15); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.3);">⚠️ Legacy Vehicle</span>')
        
        badges_str = " ".join(badges)

        # Prepare model metrics for display (use R² if available)
        metrics = models.get('metrics', {}) if isinstance(models, dict) else {}
        xgb_r2 = metrics.get('xgboost', {}).get('r2') if metrics else None
        ridge_r2 = metrics.get('ridge', {}).get('r2') if metrics else None
        conf = None
        if model_choice == 'XGBoost' and xgb_r2 is not None:
            conf = xgb_r2 * 100
        elif model_choice == 'Ridge Regression' and ridge_r2 is not None:
            conf = ridge_r2 * 100
        
        with col1:
            # High premium glowing prediction card with badges
            st.markdown(f"""
            <div class="glow-card">
                <p style="text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; font-size: 0.95rem; opacity: 0.85;">🎯 AI-VALUATED RESALE ESTIMATE</p>
                <h1>₹{predicted_price:,.0f}</h1>
                <div style="margin: 0.8rem 0;">
                    {badges_str}
                </div>
                <p style="font-size:0.95rem; opacity:0.9; font-family: Outfit, sans-serif;">Calculated via <strong>{model_choice} Engine</strong> • Confidence (R²): {f"{conf:.2f}%" if conf is not None else "N/A"}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Practical Valuation Deal Spectrum Grid
            st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem; font-size: 1.3rem; letter-spacing: -0.01em;'>💸 Practical Value Spectrum</h3>", unsafe_allow_html=True)
            st.markdown(f"""
            <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1rem; margin-bottom: 1.8rem;">
                <div class="glass-card premium-metric" style="border-top: 3px solid #EF4444; height: 100%; margin: 0; padding: 1.2rem;">
                    <h4 style="font-size: 0.75rem !important; color: #EF4444 !important; letter-spacing: 0.05em; font-weight:700;">💼 Instant Dealer Cash</h4>
                    <p style="font-size: 1.35rem !important; margin-top: 0.3rem !important;">₹{dealer_buy_price:,.0f}</p>
                    <span style="color: #9CA3AF; font-size: 0.75rem; display:block; margin-top:0.4rem;">Fast sale floor quote (-12%)</span>
                </div>
                <div class="glass-card premium-metric" style="border-top: 3px solid #8B5CF6; height: 100%; margin: 0; padding: 1.2rem; background: rgba(139, 92, 246, 0.04);">
                    <h4 style="font-size: 0.75rem !important; color: #C084FC !important; letter-spacing: 0.05em; font-weight:700;">🤝 Private Party Value</h4>
                    <p style="font-size: 1.45rem !important; color: #C084FC !important; margin-top: 0.3rem !important;">₹{predicted_price:,.0f}</p>
                    <span style="color: #9CA3AF; font-size: 0.75rem; display:block; margin-top:0.4rem;">Target for direct buyers</span>
                </div>
                <div class="glass-card premium-metric" style="border-top: 3px solid #10B981; height: 100%; margin: 0; padding: 1.2rem;">
                    <h4 style="font-size: 0.75rem !important; color: #10B981 !important; letter-spacing: 0.05em; font-weight:700;">🏢 Showroom Retail</h4>
                    <p style="font-size: 1.35rem !important; margin-top: 0.3rem !important;">₹{dealer_sell_price:,.0f}</p>
                    <span style="color: #9CA3AF; font-size: 0.75rem; display:block; margin-top:0.4rem;">Showroom list price (+10%)</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Modern tab division for advanced analytics
            tab1, tab2, tab3 = st.tabs(["📊 Market Position & Competitors", "🔮 Future Forecasting & Strategy", "💸 Finance & Deal Planner"])
            
            with tab1:
                # Dynamic Price Distribution chart using real data
                if raw_df is not None:
                    st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem; margin-top:1.5rem; font-size: 1.25rem; letter-spacing: -0.01em;'>📈 Segment Density Valuation Curve</h3>", unsafe_allow_html=True)
                    segment_prices = raw_df[(raw_df['brand'] == brand) & (raw_df['fuel_type'] == fuel_type)]['selling_price']
                    if len(segment_prices) < 10:
                        segment_prices = raw_df[raw_df['brand'] == brand]['selling_price']
                    
                    if len(segment_prices) > 3:
                        fig, ax = plt.subplots(figsize=(10, 4))
                        fig.patch.set_facecolor('#0B0B15')
                        ax.set_facecolor('#0E0E1B')
                        
                        # Beautiful colored KDE plot with custom styling matching dark dashboard theme
                        sns.kdeplot(segment_prices, color='#8B5CF6', fill=True, alpha=0.25, linewidth=2.5, ax=ax)
                        ax.axvline(predicted_price, color='#EC4899', linestyle='--', linewidth=2.5, label='Predicted Price')
                        ax.axvline(market_avg, color='#06B6D4', linestyle=':', linewidth=2, label='Market Average')
                        
                        ax.tick_params(colors='#9CA3AF', labelsize=10)
                        ax.xaxis.label.set_color('#9CA3AF')
                        ax.yaxis.label.set_color('#9CA3AF')
                        
                        ax.spines['bottom'].set_color((1, 1, 1, 0.08))
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        ax.spines['left'].set_color((1, 1, 1, 0.08))
                        
                        ax.title.set_color('#FFFFFF')
                        ax.grid(axis='both', color=(1, 1, 1, 0.02), linestyle=':')
                        
                        ax.set_title(f'Price Density Spectrum for {brand} ({fuel_type}) Segment', fontsize=11, fontweight='bold', pad=12, color='#FFFFFF')
                        ax.set_xlabel('Price (₹ in Lakhs)', fontsize=9)
                        ax.set_ylabel('Market Density', fontsize=9)
                        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'₹{x/100000:.1f}L'))
                        
                        ax.legend(facecolor='#0E0E1B', edgecolor=(1, 1, 1, 0.1), labelcolor='#FFFFFF')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

                # Feature Option A: Real-Time Competitor Listings from the dataset
                st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem; margin-top:2rem; font-size: 1.25rem;'>🚗 Closest Live Market Listings</h3>", unsafe_allow_html=True)
                closest_listings = find_similar_listings(brand, fuel_type, year, km_driven, max_power, raw_df)
                
                if closest_listings is not None and len(closest_listings) > 0:
                    l_cols = st.columns(len(closest_listings))
                    for idx, (l_idx, row) in enumerate(closest_listings.iterrows()):
                        with l_cols[idx]:
                            st.markdown(f"""
                            <div class="glass-card" style="padding: 1.3rem; border-top: 3px solid #8B5CF6; height: 100%;">
                                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;">
                                    <strong style="color:#FFFFFF; font-size:1.05rem; font-family: Outfit, sans-serif;">{row['car_name']}</strong>
                                    <span class="badge" style="background:rgba(6,182,212,0.12); color:#22D3EE; margin:0; font-size: 0.8rem; border: 1px solid rgba(6,182,212,0.25);">₹{row['selling_price']:,.0f}</span>
                                </div>
                                <div style="font-size:0.85rem; color:#9CA3AF; line-height:1.7;">
                                    📅 <strong style="color:#D1D5DB;">Mfg Year:</strong> {row['year']}<br>
                                    🧭 <strong style="color:#D1D5DB;">Kilometers:</strong> {row['km_driven']:,} km<br>
                                    🔌 <strong style="color:#D1D5DB;">Power:</strong> {row['max_power']} BHP<br>
                                    ⚙️ <strong style="color:#D1D5DB;">Transmission:</strong> {row['transmission_type']}<br>
                                    ⛽ <strong style="color:#D1D5DB;">Fuel:</strong> {row['fuel_type']}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.info("No matching competitor listings found in this segment.")
                    
            with tab2:
                # Feature Option B: Dynamic 5-Year Depreciation Line Chart
                st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem; font-size: 1.25rem;'>🔮 5-Year ML-Driven Value Projection</h3>", unsafe_allow_html=True)
                
                future_years = []
                future_prices = []
                for offset in range(0, 6):
                    proj_df = create_input_features(
                        brand, year, fuel_type, transmission_type, seller_type,
                        km_driven, engine, max_power, mileage, seats, feature_columns, model=model, future_offset=offset
                    )
                    proj_val = predict_price(proj_df, models, model_choice)
                    # Apply condition multipliers to future values too for consistency
                    proj_val = proj_val * overall_modifier
                    future_years.append(datetime.now().year + offset)
                    future_prices.append(proj_val)
                
                # Draw projection line chart
                fig, ax = plt.subplots(figsize=(10, 4))
                fig.patch.set_facecolor('#0B0B15')
                ax.set_facecolor('#0E0E1B')
                
                # Plot line and dots with glowing gradient effects
                ax.plot(future_years, future_prices, color='#EC4899', marker='o', linewidth=3, markersize=8, label='Forecasted Value')
                for x, y_val in zip(future_years, future_prices):
                    ax.annotate(f'₹{y_val/100000:.2f}L', (x, y_val), textcoords="offset points", xytext=(0,10), ha='center', color='#FFFFFF', fontweight='bold', fontsize=9)
                    
                ax.tick_params(colors='#9CA3AF', labelsize=10)
                ax.xaxis.label.set_color('#9CA3AF')
                ax.yaxis.label.set_color('#9CA3AF')
                
                ax.spines['bottom'].set_color((1, 1, 1, 0.08))
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_color((1, 1, 1, 0.08))
                
                ax.title.set_color('#FFFFFF')
                ax.grid(axis='both', color=(1, 1, 1, 0.02), linestyle=':')
                
                ax.set_title('Machine Learning Resale Value Depreciation Curve (5-Year Horizon)', fontsize=11, fontweight='bold', pad=12, color='#FFFFFF')
                ax.set_xlabel('Timeline Year', fontsize=9)
                ax.set_ylabel('Projected Valuation (₹)', fontsize=9)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'₹{x/100000:.1f}L'))
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                # Market comparative matrix table
                st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:0.5rem; margin-top:2rem; font-size: 1.25rem;'>📊 Dynamic Market Comparative Matrix</h3>", unsafe_allow_html=True)
                
                diff_from_avg = predicted_price - market_avg
                diff_percentage = (diff_from_avg / market_avg * 100) if market_avg > 0 else 0
                floor_diff = ((predicted_price - market_min)/market_min*100) if market_min>0 else 0
                ceil_diff = ((market_max - predicted_price)/market_max*100) if market_max>0 else 0
                
                avg_color = '#10B981' if diff_percentage >= 0 else '#EF4444'
                
                st.markdown(f"""
                <table class="premium-table">
                  <thead>
                    <tr>
                      <th>Segment Metric</th>
                      <th style="text-align: right;">Resale Value</th>
                      <th style="text-align: right;">Market Variance</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td style="font-weight: 600; color: #FFFFFF;">AI Valuation Result</td>
                      <td style="text-align: right; font-weight: 700; color: #C084FC;">₹{predicted_price:,.0f}</td>
                      <td style="text-align: right; color: #9CA3AF; font-weight: 500;">Current Baseline</td>
                    </tr>
                    <tr>
                      <td>Market Segment Average</td>
                      <td style="text-align: right; font-weight: 700;">₹{market_avg:,.0f}</td>
                      <td style="text-align: right; color: {avg_color}; font-weight: 600;">{diff_percentage:+.2f}% vs Avg</td>
                    </tr>
                    <tr>
                      <td>Segment Floor Price</td>
                      <td style="text-align: right; font-weight: 700;">₹{market_min:,.0f}</td>
                      <td style="text-align: right; color: #10B981; font-weight: 600;">+{floor_diff:.1f}% above Floor</td>
                    </tr>
                    <tr>
                      <td>Segment Ceiling Price</td>
                      <td style="text-align: right; font-weight: 700;">₹{market_max:,.0f}</td>
                      <td style="text-align: right; color: #EF4444; font-weight: 600;">-{ceil_diff:.1f}% below Ceiling</td>
                    </tr>
                  </tbody>
                </table>
                """, unsafe_allow_html=True)
                
            with tab3:
                # Dynamic EMI / Finance Planner Widget
                st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem; font-size: 1.25rem;'>💸 Auto Loan & Monthly Installment (EMI) Planner</h3>", unsafe_allow_html=True)
                
                ec1, ec2 = st.columns(2)
                with ec1:
                    st.markdown("<p style='color:#9CA3AF; font-weight:600; font-size:0.8rem; text-transform:uppercase;'>Configure Auto Loan Details</p>", unsafe_allow_html=True)
                    # Sliders for loan configurations
                    downpayment = st.slider("Downpayment Amount (₹)", 
                                            min_value=0, 
                                            max_value=int(predicted_price * 0.90), 
                                            value=int(predicted_price * 0.20), 
                                            step=10000, 
                                            format="₹%d")
                                            
                    tenure_months = st.slider("Loan Duration (Tenure)", 
                                              min_value=12, 
                                              max_value=60, 
                                              value=36, 
                                              step=12, 
                                              format="%d Months")
                                              
                    interest_rate = st.slider("Annual Interest Rate (%)", 
                                              min_value=5.0, 
                                              max_value=18.0, 
                                              value=9.5, 
                                              step=0.1, 
                                              format="%.1f%%")
                
                with ec2:
                    # Mathematical EMI formulation: P * r * (1+r)^n / ((1+r)^n - 1)
                    principal = predicted_price - downpayment
                    monthly_interest = (interest_rate / 12) / 100
                    
                    if monthly_interest > 0:
                        emi = (principal * monthly_interest * ((1 + monthly_interest)**tenure_months)) / (((1 + monthly_interest)**tenure_months) - 1)
                    else:
                        emi = principal / tenure_months
                        
                    total_payment = emi * tenure_months
                    interest_payable = total_payment - principal
                    
                    st.markdown(f"""
                    <div class="glass-card" style="border-left: 4px solid #DB2777; height: 100%; margin:0; padding:1.5rem;">
                        <h4 style="margin:0 0 0.5rem 0; color:#9CA3AF; font-size:0.85rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em;">Calculated Monthly EMI</h4>
                        <h2 style="color:#FFFFFF; font-family:Outfit, sans-serif; font-size:2.2rem; font-weight:800; margin:0.3rem 0;">₹{emi:,.0f} <span style="font-size:1rem; font-weight:400; color:#9CA3AF;">/ month</span></h2>
                        <hr style="border:0; border-top: 1px solid rgba(255,255,255,0.05); margin: 0.8rem 0;">
                        <div style="font-size:0.85rem; color:#9CA3AF; line-height:1.6;">
                            🏦 <strong style="color:#D1D5DB;">Loan Principal:</strong> ₹{principal:,.0f}<br>
                            📈 <strong style="color:#D1D5DB;">Interest Payable:</strong> ₹{interest_payable:,.0f}<br>
                            💰 <strong style="color:#D1D5DB;">Total Repayment:</strong> ₹{total_payment:,.0f}<br>
                            📊 <strong style="color:#D1D5DB;">Interest ratio:</strong> {interest_payable / total_payment * 100:.1f}% of total deal
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
            # Dynamic Appraisal Report Generator
            report_text = f"""==================================================
AUTOVALUATE PRO VEHICLE VALUATION REPORT
==================================================
Brand: {brand}
Model: {model}
Mfg Year: {year}
Engine Size: {engine} CC
Max Power: {max_power} BHP
Fuel Efficiency: {mileage} KM/L
KM Driven: {km_driven:,} km
Transmission: {transmission_type}
Fuel Type: {fuel_type}
Seats: {seats}

--------------------------------------------------
PHYSICAL CONDITION & VEHICLE HISTORY
--------------------------------------------------
Body & Paint: {body_condition}
Mechanicals: {mech_condition}
Service Logs: {service_history}
AI Value Modifier: {overall_modifier:.2f}x

--------------------------------------------------
MARKET VALUE SPECTRUM ESTIMATES
--------------------------------------------------
Private Party Value:  ₹{predicted_price:,.0f}
Instant Dealer Cash:  ₹{dealer_buy_price:,.0f}
Showroom Retail:      ₹{dealer_sell_price:,.0f}

--------------------------------------------------
AUTO FINANCE PLANNING
--------------------------------------------------
Chosen tenure:        {tenure_months} Months
Downpayment:          ₹{downpayment:,.0f}
Loan Principal:       ₹{principal:,.0f}
Annual Interest Rate: {interest_rate}%
Monthly EMI:          ₹{emi:,.0f}/mo
Total Repayment:      ₹{total_payment:,.0f}
Total Interest Paid:  ₹{interest_payable:,.0f}
==================================================
Generated via AutoValuate Pro AI Engine.
"""
            st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                label="📥 DOWNLOAD VALUATION REPORT",
                data=report_text,
                file_name=f"AutoValuate_{brand}_{model}_{year}.txt",
                mime="text/plain",
                use_container_width=True
            )
            
        with col2:
            # Model Diagnostics Card
            st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem; font-size: 1.3rem; letter-spacing: -0.01em;'>⚡ Engine Analytics</h3>", unsafe_allow_html=True)
            with st.container():
                st.markdown(f"""
                <div class="glass-card">
                    <h4 style='color: #FFFFFF; margin:0 0 1rem 0; font-family: Outfit, sans-serif; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 0.5rem; font-size: 1.05rem;'>Model Evaluation Info</h4>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.75rem; font-size: 0.9rem;'>
                        <span style='color: #9CA3AF;'>Selected Core:</span>
                        <strong style='color: #8B5CF6; font-family: Outfit, sans-serif;'>{model_choice}</strong>
                    </div>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.75rem; font-size: 0.9rem;'>
                        <span style='color: #9CA3AF;'>Segment Volatility:</span>
                        <strong style='color: #06B6D4; font-family: Outfit, sans-serif;'>{similar_count} matching listings</strong>
                    </div>
                    <div style='display:flex; justify-content:space-between; font-size: 0.9rem;'>
                        <span style='color: #9CA3AF;'>Valuation Variance:</span>
                        <strong style='color: #EC4899; font-family: Outfit, sans-serif;'>{f"±{conf:.1f}%" if conf is not None else "N/A"}</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
            # Dynamic smart tips customized based on vehicle parameters
            st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem; margin-top:1.5rem; font-size: 1.3rem;'>💡 Customized Selling Strategy</h3>", unsafe_allow_html=True)
            age = 2025 - year
            
            tips_list = []
            if age > 8:
                tips_list.append({
                    'icon': '⚠️',
                    'title': 'High Age Depreciation',
                    'desc': 'High age restricts pricing. Emphasize complete service histories, timing belt swaps, and fresh detailing to stand out.'
                })
            else:
                tips_list.append({
                    'icon': '✨',
                    'title': 'Premium Age Retention',
                    'desc': 'Your vehicle sits inside the premium low-depreciation age bracket. Market as a highly pristine, single-owner specimen.'
                })
                
            if km_driven > 80000:
                tips_list.append({
                    'icon': '🔧',
                    'title': 'Major Mileage Audit',
                    'desc': 'High mileage alert. Keep tire tread status, mechanical bills, and insurance policy papers ready to reassure buyers.'
                })
            else:
                tips_list.append({
                    'icon': '🚀',
                    'title': 'Low Usage Premium',
                    'desc': 'Low mileage creates massive buyer interest. Maintain a premium ask price, and promote original engine specs and pristine body paint.'
                })
                
            if max_power > 140:
                tips_list.append({
                    'icon': '🏎️',
                    'title': 'Enthusiast Segment Focus',
                    'desc': 'High power profiles sell best on enthusiast clubs/portals rather than trade-in yards. Target premium performance buyers directly.'
                })
            else:
                tips_list.append({
                    'icon': '⛽',
                    'title': 'Practical Commuter Pitch',
                    'desc': 'Highly practical engine size. Highlight outstanding fuel efficiency (KM/L) and cheap annual service bills to target daily commuters.'
                })
                
            tips_html = ""
            for tip in tips_list:
                tips_html += f'<div style="display: flex; align-items: flex-start; gap: 0.8rem; margin-bottom: 1.1rem;"><span style="font-size: 1.25rem; line-height: 1.2;">{tip["icon"]}</span><div><strong style="color: #FFFFFF; font-size: 0.95rem; font-family: Outfit, sans-serif;">{tip["title"]}</strong><p style="margin: 0.2rem 0 0 0; color: #9CA3AF; font-size: 0.85rem; line-height: 1.45;">{tip["desc"]}</p></div></div>'
                
            st.markdown(f'<div class="glass-card" style="padding: 1.5rem;"><h4 style="color: #FFFFFF; font-family: Outfit, sans-serif; margin-top:0; margin-bottom: 1.2rem; font-size: 1.05rem; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 0.5rem;">Tactical Recommendations</h4><div style="display: flex; flex-direction: column;">{tips_html}</div></div>', unsafe_allow_html=True)
            
            # Interactive feature importances (highly premium machine learning visualization)
            st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem; margin-top:1.5rem; font-size: 1.3rem;'>🔬 Feature Importance Profile</h3>", unsafe_allow_html=True)
            
            # Draw feature importance plot
            importances = models['xgboost'].feature_importances_
            importance_series = pd.Series(importances, index=feature_columns)
            
            # Group categorical importances for nicer display
            grouped_importances = {
                'Engine Power (BHP)': importance_series.get('max_power', 0.0),
                'Vehicle Age (Years)': importance_series.get('vehicle_age', 0.0) + importance_series.get('year', 0.0),
                'Transmission Type': sum([v for k, v in importance_series.items() if 'transmission_type' in k]),
                'Brand Premium': sum([v for k, v in importance_series.items() if 'brand' in k]),
                'Engine Size (CC)': importance_series.get('engine', 0.0),
                'Kilometer Counter': importance_series.get('km_driven', 0.0),
                'Fuel Efficiency': importance_series.get('mileage', 0.0),
                'Model Variety': sum([v for k, v in importance_series.items() if 'model' in k])
            }
            
            imp_df = pd.DataFrame(list(grouped_importances.items()), columns=['Feature Group', 'Relative Weight']).sort_values(by='Relative Weight', ascending=True)
            
            fig, ax = plt.subplots(figsize=(8, 4.5))
            fig.patch.set_facecolor('#0B0B15')
            ax.set_facecolor('#0E0E1B')
            
            # Premium color gradient for importance
            colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(imp_df)))
            bars = ax.barh(imp_df['Feature Group'], imp_df['Relative Weight'], color=colors, height=0.6, edgecolor=(1, 1, 1, 0.05), linewidth=1)
            
            # Beautify
            ax.tick_params(colors='#9CA3AF', labelsize=10)
            ax.xaxis.label.set_color('#9CA3AF')
            ax.yaxis.label.set_color('#9CA3AF')
            
            # Set custom float colors for Matplotlib native compatibility
            ax.spines['bottom'].set_color((1, 1, 1, 0.08))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color((1, 1, 1, 0.08))
            
            ax.grid(axis='x', color=(1, 1, 1, 0.02), linestyle=':')
            ax.set_xlabel('Relative Importance (Weight)', fontsize=9)
            ax.set_title('AI Pricing Weight Breakdown', fontsize=11, fontweight='bold', color='#FFFFFF', pad=12)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    else:
        # Initial greeting and setup screen
        with col1:
            st.markdown("""
            <div class="glass-card" style="text-align: center; padding: 4.5rem 2rem;">
                <span style="font-size: 5rem;">🚗</span>
                <h2 style="font-family: Outfit, sans-serif; font-weight:700; margin-top:1.5rem; color:#FFFFFF;">Ready for Valuation</h2>
                <p style="color: #9CA3AF; font-size: 1.1rem; max-width: 500px; margin: 0.5rem auto 2rem auto;">
                    Adjust the physical parameters, engine configurations, condition levels, and selected ML model in the sidebar, then trigger the evaluation engine.
                </p>
                <div style="display:flex; justify-content:center; gap: 2rem;">
                    <div style="text-align:left;">
                        <strong>Step 1:</strong> Select brand and specifications
                    </div>
                    <div style="text-align:left;">
                        <strong>Step 2:</strong> Click "Valuate Vehicle" button
                    </div>
                    <div style="text-align:left;">
                        <strong>Step 3:</strong> View instant visual report
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Key statistics highlights
            st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem;'>📊 Dataset Overview & Capabilities</h3>", unsafe_allow_html=True)
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.markdown(f"""
                <div class="glass-card premium-metric">
                    <h4>Total Records</h4>
                    <p>{len(raw_df) if raw_df is not None else 15411:,}</p>
                    <span style='color: #9CA3AF; font-size: 0.85rem;'>Used Car Sales Transactions</span>
                </div>
                """, unsafe_allow_html=True)
            with rc2:
                st.markdown(f"""
                <div class="glass-card premium-metric">
                    <h4>Brands Tracked</h4>
                    <p>{len(sample_data['brands']) if sample_data is not None else 32}</p>
                    <span style='color: #9CA3AF; font-size: 0.85rem;'>Luxury to Budget Segments</span>
                </div>
                """, unsafe_allow_html=True)
            with rc3:
                st.markdown(f"""
                <div class="glass-card premium-metric">
                    <h4>Max Model R² Score</h4>
                    <p>94.99%</p>
                    <span style='color: #9CA3AF; font-size: 0.85rem;'>Via XGBoost Regressor</span>
                </div>
                """, unsafe_allow_html=True)
                
        with col2:
            st.markdown("<h3 style='font-family: Outfit, sans-serif; font-weight:600; margin-bottom:1rem;'>🔮 Model Architecture</h3>", unsafe_allow_html=True)
            st.markdown("""
            <div class="glass-card">
                <h4 style="color:#FFFFFF; font-family: Outfit, sans-serif; margin-top:0; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 0.5rem;">XGBoost Regressor</h4>
                <p style="color: #9CA3AF; font-size:0.9rem; line-height: 1.5;">
                    Our primary engine uses decision tree boosting with regularized gradient descent. It automatically handles non-linear relationships, multi-collinear inputs, and complex interactions between brands, body styles, and age metrics.
                </p>
                <div style="margin-top: 0.5rem;"><span class="badge badge-purple">Highly Recommended</span></div>
            </div>
            
            <div class="glass-card">
                <h4 style="color:#FFFFFF; font-family: Outfit, sans-serif; margin-top:0; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 0.5rem;">Ridge Regression</h4>
                <p style="color: #9CA3AF; font-size:0.9rem; line-height: 1.5;">
                    Our baseline comparison uses a linear regression framework with L2 regularization (weight decay) to prevent overfitting in sparse hot-encoded categorical dimensions.
                </p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
