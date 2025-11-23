from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)
CORS(app)

# Load the trained model pipelines
try:
    pipe_rf = joblib.load("pipe_rf.joblib")
    pipe_gbr = joblib.load("pipe_gbr.joblib")
    print("Models loaded successfully")
except Exception as e:
    print(f"Error loading models: {e}")
    pipe_rf = None
    pipe_gbr = None

# Default values for all features
DEFAULT_VALUES = {
    # Basic Information
    'Id': 1, 'MSSubClass': 60, 'MSZoning': 'RL', 'LotFrontage': 70.0, 'LotArea': 10000,
    'Street': 'Pave', 'Alley': 'None', 'LotShape': 'Reg', 'LandContour': 'Lvl',
    'Utilities': 'AllPub', 'LotConfig': 'Inside', 'LandSlope': 'Gtl',
    'Neighborhood': 'NAmes', 'Condition1': 'Norm', 'Condition2': 'Norm',
    'BldgType': '1Fam', 'HouseStyle': '1Story', 'OverallQual': 5,
    'OverallCond': 5, 'YearBuilt': 2000, 'YearRemodAdd': 2000,
    
    # Exterior Features
    'RoofStyle': 'Gable', 'RoofMatl': 'CompShg', 'Exterior1st': 'VinylSd',
    'Exterior2nd': 'VinylSd', 'MasVnrType': 'None', 'MasVnrArea': 0,
    'ExterQual': 'TA', 'ExterCond': 'TA',
    
    # Foundation & Basement
    'Foundation': 'CBlock', 'BsmtQual': 'TA', 'BsmtCond': 'TA',
    'BsmtExposure': 'No', 'BsmtFinType1': 'Unf', 'BsmtFinSF1': 0,
    'BsmtFinType2': 'Unf', 'BsmtFinSF2': 0, 'BsmtUnfSF': 0,
    'TotalBsmtSF': 0, 'BsmtFullBath': 0, 'BsmtHalfBath': 0,
    
    # Interior Features
    'Heating': 'GasA', 'HeatingQC': 'TA', 'CentralAir': 'Y',
    'Electrical': 'SBrkr', 'KitchenAbvGr': 1, 'KitchenQual': 'TA',
    'Functional': 'Typ',
    
    # Rooms & Areas
    '1stFlrSF': 1000, '2ndFlrSF': 0, 'LowQualFinSF': 0, 'GrLivArea': 1500,
    'BsmtFullBath': 0, 'BsmtHalfBath': 0, 'FullBath': 2, 'HalfBath': 1,
    'BedroomAbvGr': 3, 'KitchenAbvGr': 1, 'TotRmsAbvGrd': 6,
    'Fireplaces': 0, 'FireplaceQu': 'None',
    
    # Garage
    'GarageType': 'Attchd', 'GarageYrBlt': 2000, 'GarageFinish': 'Unf',
    'GarageCars': 2, 'GarageArea': 400, 'GarageQual': 'TA', 'GarageCond': 'TA',
    'PavedDrive': 'Y',
    
    # Porches & Decks
    'WoodDeckSF': 0, 'OpenPorchSF': 0, 'EnclosedPorch': 0, '3SsnPorch': 0,
    'ScreenPorch': 0,
    
    # Pool & Misc
    'PoolArea': 0, 'PoolQC': 'None', 'Fence': 'None', 'MiscFeature': 'None',
    'MiscVal': 0,
    
    # Sale Information
    'MoSold': 6, 'YrSold': 2024, 'SaleType': 'WD', 'SaleCondition': 'Normal',
    
    # Engineered Features (will be calculated)
    'TotalSF': 0, 'HouseAge': 0, 'RemodAge': 0, 'HasPool': 0, 'HasGarage': 0,
    'TotalBath': 0
}

# Feature engineering function (complete version)
def preprocess_input(data):
    """Preprocess the input data to match training features"""
    # Start with default values
    processed_data = DEFAULT_VALUES.copy()
    
    # Update with user-provided data
    for key, value in data.items():
        if key in processed_data:
            processed_data[key] = value
    
    # Create DataFrame
    df = pd.DataFrame([processed_data])
    
    # Create engineered features
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["HouseAge"] = 2025 - df["YearBuilt"]
    df["RemodAge"] = 2025 - df["YearRemodAdd"]
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["HasGarage"] = (df["GarageType"] == "None").astype(int)
    df["TotalBath"] = df["FullBath"] + 0.5 * df["HalfBath"] + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    
    # Handle missing values for categorical features
    categorical_none = [
        "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType", 
        "GarageFinish", "GarageQual", "GarageCond", "BsmtQual", "BsmtCond", 
        "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "MasVnrType"
    ]
    
    for c in categorical_none:
        if c in df.columns:
            df[c] = df[c].fillna("None")
    
    # Handle missing values for numerical features
    area_zero = ["GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1", 
                 "BsmtUnfSF", "TotalBsmtSF", "MasVnrArea"]
    for c in area_zero:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    
    # Fill remaining missing values
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    
    for c in obj_cols:
        df[c] = df[c].fillna("None")
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    
    # Quality mappings
    qual_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
    quals_cols = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC", 
                  "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
    
    for c in quals_cols:
        if c in df.columns:
            df[c] = df[c].map(qual_map).fillna(0)
    
    func_map = {"Typ": 8, "Min1": 7, "Min2": 6, "Mod": 5, "Maj1": 4, "Maj2": 3, "Sev": 2, "Sal": 1}
    if "Functional" in df.columns:
        df["Functional"] = df["Functional"].map(func_map).fillna(8)
    
    # Log transform skewed features (same as in training)
    num_feats = df.select_dtypes(include=["int64", "float64"]).columns
    exclude_log = {"MSSubClass", "OverallQual", "OverallCond", "YrSold", "MoSold", 
                   "YearBuilt", "YearRemodAdd", "HouseAge", "RemodAge", "Id"}
    
    skewed_features = [c for c in num_feats if c not in exclude_log]
    for c in skewed_features:
        if c in df.columns:
            df[c] = np.log1p(df[c])
    
    return df

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if pipe_rf is None or pipe_gbr is None:
            return jsonify({"error": "Models not loaded"}), 500
        
        data = request.get_json()
        print(f"Received data keys: {list(data.keys())}")
        
        # Preprocess the input
        processed_data = preprocess_input(data)
        print(f"Processed data shape: {processed_data.shape}")
        
        # Make predictions
        pred_rf_log = pipe_rf.predict(processed_data)[0]
        pred_gbr_log = pipe_gbr.predict(processed_data)[0]
        
        # Convert from log space to actual prices
        pred_rf = np.expm1(pred_rf_log)
        pred_gbr = np.expm1(pred_gbr_log)
        
        # Ensemble prediction
        pred_ensemble = (pred_rf + pred_gbr) / 2.0
        
        # Calculate confidence based on model agreement
        agreement_ratio = abs(pred_rf - pred_gbr) / pred_ensemble
        if agreement_ratio < 0.05:
            confidence = "high"
        elif agreement_ratio < 0.1:
            confidence = "medium"
        else:
            confidence = "low"
        
        return jsonify({
            "predicted_price": round(pred_ensemble, 2),
            "random_forest_prediction": round(pred_rf, 2),
            "gradient_boosting_prediction": round(pred_gbr, 2),
            "confidence": confidence
        })
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return jsonify({"error": str(e)}), 400

@app.route('/features', methods=['GET'])
def get_features():
    """Return the important features and their expected ranges"""
    feature_info = {
        "OverallQual": {"description": "Overall material and finish quality", "range": [1, 10]},
        "TotalSF": {"description": "Total square footage", "range": [500, 5000]},
        "GrLivArea": {"description": "Above grade living area square feet", "range": [500, 5000]},
        "GarageCars": {"description": "Size of garage in car capacity", "range": [0, 4]},
        "FullBath": {"description": "Full bathrooms above grade", "range": [0, 4]},
        "YearBuilt": {"description": "Original construction year", "range": [1870, 2020]},
        "LotArea": {"description": "Lot size in square feet", "range": [1000, 50000]},
        "BedroomAbvGr": {"description": "Bedrooms above grade", "range": [0, 8]},
        "TotRmsAbvGrd": {"description": "Total rooms above grade", "range": [2, 15]}
    }
    return jsonify(feature_info)

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "models_loaded": pipe_rf is not None and pipe_gbr is not None,
        "message": "House Price Prediction API is running"
    })

if __name__ == '__main__':
    print("Starting House Price Prediction Server...")
    print("API endpoints:")
    print("  - POST /predict - Make house price prediction")
    print("  - GET /features - Get feature information")
    print("  - GET /health - Health check")
    print("\nStart the frontend by opening frontend/index.html in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000)