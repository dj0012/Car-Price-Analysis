# AutoValuate Pro 🚗⚡

An enterprise-grade used car resale valuation platform featuring a mathematically robust machine learning engine (**XGBoost** and **Ridge Regression**) and an interactive, visually stunning glassmorphism dashboard built with Streamlit.

---

## 🌟 Key Features

### 1. 🧠 Leak-Free ML Valuation Engine
- **Target Leakage Fixed**: Eliminated mathematical target leakage (via `price_per_km` target-dependent features), ensuring genuine used car pricing predictions.
- **High-Performance XGBoost Model**: Achieved a clean, robust **94.99% R² score** (MAE: ₹91,665.62) generalizing across all budget and luxury brands.
- **Regularized Ridge Baseline**: Secondary baseline model utilizing standard Standard Scaling and L2 regularization to prevent overfitting on sparsed, hot-encoded categorical variables (**79.37% R² score**).

### 2. 🎨 Premium Glassmorphism Dark Dashboard
- Sleek night-slate theme (`#0B0B15` / `#0E0E1B`) utilizing premium typography (Google Fonts `Outfit` and `Plus Jakarta Sans`) and smooth hover animations.
- Complete visual masking of Streamlit's default white headers, borders, and slider styles.

### 3. 🚗 Live Market Competitor Listings
- Dynamic, real-time dataset filtering from `cardekho_dataset.csv`.
- Uses a normalized vector distance formula (comparing manufacturing year, mileage, and power) to render the 3 closest actual listed cars side-by-side in custom cards.

### 4. 🔮 5-Year Value Forecasting & Density Curves
- Renders an interactive **Segment Density Valuation Curve** (KDE) demonstrating exactly where the car stands in relation to market density.
- Generates a **5-Year ML-Driven Resale Depreciation Curve** by dynamically running future mileage and age offsets into the XGBoost regressor model.

### 5. 🔧 Condition & Maintenance Price Modifiers
- Integrated real-world valuation logic adjusting AI predictions according to Body Finish (Spotless to Repairs Needed), Mechanical Status (Pristine to High Wear), and authorized Dealership Service History logs.

### 6. 💸 3-Tier Value Deal Spectrum
- Renders custom comparative cash blocks detailing:
  1. `💼 Instant Dealer Cash-out`: Floor buyout quote (-12%).
  2. `🤝 Private Party Value`: Target price for direct buyer transactions.
  3. `🏢 Showroom Retail`: Showroom purchase estimation (+10%).

### 7. 🏦 Auto Loan & Monthly EMI Planner
- Custom calculator processing downpayments, month durations, and APR rates to dynamically render monthly EMIs, total interest payable, and overall loan interest ratios.

### 📥 8. Downloadable Appraisal Report
- One-click text compiler exporting a clean, formatted **Appraisal Report** containing all specs, condition modifiers, value spectrums, and financing logs to your local machine.

---

## 📁 Project Structure

```
car-price-analysis/
├── cardekho_dataset.csv       # Used car dataset (15,411 transactions)
├── train_model.py             # Preprocessing & ML model training script
├── test_models.py             # Terminal prediction validator script
├── streamlit_app.py           # Premium web application dashboard
├── requirements.txt           # Python application dependencies
├── run_app.sh                 # [macOS/Linux] Double-click executable launcher
├── run_app.bat                # [Windows] Double-click executable launcher
├── README.md                  # System product documentation
├── car_price_models.pkl       # Trained ML binary models (generated)
├── feature_columns.pkl        # Encoded features metadata (generated)
└── sample_data.pkl            # Cache boundary lists for UI range (generated)
```

---

## 🚀 Usage Instructions

### 1. Installation
Clone this workspace and install python dependencies:
```bash
pip install -r requirements.txt
```

### 2. Train Models
Train the leak-free XGBoost and Ridge regressors:
```bash
python train_model.py
```
This processes the dataset, trains the clean estimators, and exports `car_price_models.pkl` and boundary lists.

### 3. Run the App
Launch the interactive web application:

* **On macOS / Linux**:
  ```bash
  ./run_app.sh
  ```
* **On Windows**:
  ```cmd
  run_app.bat
  ```

---

## 📊 ML Model Performance comparison

Calculated on clean, leak-free used car variables:

| Evaluation Metric | XGBoost Regressor | Ridge Regression |
| :--- | :---: | :---: |
| **R² Score (Accuracy)** | **94.99%** | **79.37%** |
| **Mean Absolute Error (MAE)** | **₹91,665.62** | **₹178,215.79** |
| **Root Mean Squared Error (RMSE)**| **₹194,183.26** | **₹394,095.77** |

---

## 💡 Support
For any questions, verify that models are fully trained and output files exist in the project directory before launching Streamlit. Happy Predicting! 🚗💰
