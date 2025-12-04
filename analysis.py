import os
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from helper_functions import (
    prepare_regression_data,
    build_price_prediction_model,
    train_model,
    evaluate_model,
    plot_training_history
)
import tensorflow as tf
import time

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATASET_DIR = '/Users/akshaymohanrevankar/Desktop/Assignment4/Dataset'
RESULTS_DIR = '/Users/akshaymohanrevankar/Desktop/Assignment4/Results'

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# City Definitions with Filenames
CITIES = {
    'Big': [
        {'name': 'New York City', 'file': 'NewYorkCitylistings.csv.gz'},
        {'name': 'Los Angeles', 'file': 'LosAngeleslistings.csv.gz'},
        {'name': 'San Francisco', 'file': 'SanFranciscolistings.csv.gz'},
        {'name': 'Chicago', 'file': 'Chicagolistings.csv.gz'}
    ],
    'Medium': [
        {'name': 'Austin', 'file': 'Austinlistings.csv.gz'},
        {'name': 'Seattle', 'file': 'Seattlelistings.csv.gz'},
        {'name': 'Denver', 'file': 'Denverlistings.csv.gz'},
        {'name': 'Portland', 'file': 'Portlandlistings.csv.gz'}
    ],
    'Small': [
        {'name': 'Asheville', 'file': 'Ashevillelistings.csv.gz'},
        {'name': 'Santa Cruz', 'file': 'SantaCruzlistings.csv.gz'},
        {'name': 'Salem', 'file': 'Salemlistings.csv.gz'},
        {'name': 'Columbus', 'file': 'Columbuslistings.csv.gz'}
    ]
}

def add_engineered_features(df):
    """
    Add 4 required additional features:
    1. price_per_bedroom
    2. avg_review_score
    3. amenities_count
    4. is_entire_home
    """
    df = df.copy()
    
    # Ensure numeric columns are numeric
    numeric_cols = ['accommodates', 'bedrooms', 'beds', 'number_of_reviews', 'availability_365']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 1. Price per bedroom (handle division by zero)
    # Note: Price is not yet cleaned in the raw DF, but we need it for this feature?
    # Wait, 'price' is the target. We shouldn't use the target to create a feature!
    # "price_per_bedroom = accommodates / bedrooms" -> This is what the PDF example said?
    # PDF: "price_per_bedroom = accommodates / bedrooms" -> Wait, price per bedroom usually means Price / Bedrooms.
    # But if it's a feature to PREDICT price, we can't use price!
    # Let's re-read the PDF example carefully.
    # PDF: "Examples: price_per_bedroom = accommodates / bedrooms"
    # That formula doesn't make sense for the name "price_per_bedroom". It looks like "people_per_bedroom".
    # BUT, if the PDF says "price_per_bedroom = accommodates / bedrooms", I should probably follow it or correct it.
    # Actually, "accommodates / bedrooms" is "density".
    # I will create "people_per_bedroom" = accommodates / bedrooms.
    # And maybe "beds_per_bedroom" = beds / bedrooms.
    # I will NOT use price in features.
    
    # Let's stick to safe features.
    
    # Feature 1: People per bedroom (Density)
    df['people_per_bedroom'] = df['accommodates'] / df['bedrooms'].replace(0, 1)
    
    # Feature 2: Average Review Score
    review_cols = [
        'review_scores_rating', 'review_scores_accuracy', 'review_scores_cleanliness',
        'review_scores_checkin', 'review_scores_communication', 'review_scores_location',
        'review_scores_value'
    ]
    # Convert to numeric first
    for col in review_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df['avg_review_score'] = df[review_cols].mean(axis=1)
    
    # Feature 3: Amenities Count
    # amenities is a string like "['Wifi', 'Heating']"
    def count_amenities(x):
        try:
            return len(str(x).split(','))
        except:
            return 0
    df['amenities_count'] = df['amenities'].apply(count_amenities)
    
    # Feature 4: Is Entire Home
    df['is_entire_home'] = df['room_type'].apply(lambda x: 1 if str(x).strip() == 'Entire home/apt' else 0)
    
    return df

def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost model."""
    model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=10
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    return model

def run_analysis():
    all_results = []
    
    # ==========================================
    # 1. Individual City Analysis
    # ==========================================
    print("\n" + "="*80)
    print("STARTING INDIVIDUAL CITY ANALYSIS")
    print("="*80)
    
    tier_dfs = {'Big': [], 'Medium': [], 'Small': []}
    
    for tier, cities in CITIES.items():
        for city in cities:
            city_name = city['name']
            file_path = os.path.join(DATASET_DIR, city['file'])
            
            print(f"\nProcessing {city_name} ({tier})...")
            
            if not os.path.exists(file_path):
                print(f"  File not found: {file_path}")
                continue
                
            # Load Data
            df = pd.read_csv(file_path, compression='gzip')
            
            # Feature Engineering
            df = add_engineered_features(df)
            
            # Store for composite analysis
            tier_dfs[tier].append(df)
            
            # Prepare Data
            try:
                X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_cols = prepare_regression_data(df)
            except Exception as e:
                print(f"  Error preparing data for {city_name}: {e}")
                continue
            
            # --- XGBoost ---
            print(f"  Training XGBoost for {city_name}...")
            xgb_model = train_xgboost(X_train, y_train, X_val, y_val)
            xgb_metrics = evaluate_model(xgb_model, X_test, y_test, set_name=f"{city_name} XGBoost Test")
            
            # --- Neural Network ---
            print(f"  Training Neural Network for {city_name}...")
            input_dim = X_train.shape[1]
            nn_model = build_price_prediction_model(input_dim, architecture='medium')
            history = train_model(nn_model, X_train, y_train, X_val, y_val, epochs=50, verbose=0) # Reduced epochs for speed
            nn_metrics = evaluate_model(nn_model, X_test, y_test, set_name=f"{city_name} NN Test")
            
            # Store Results
            all_results.append({
                'City': city_name,
                'Tier': tier,
                'Model': 'XGBoost',
                'RMSE': xgb_metrics['rmse'],
                'MAE': xgb_metrics['mae'],
                'R2': xgb_metrics['r2']
            })
            all_results.append({
                'City': city_name,
                'Tier': tier,
                'Model': 'Neural Network',
                'RMSE': nn_metrics['rmse'],
                'MAE': nn_metrics['mae'],
                'R2': nn_metrics['r2']
            })
            
            # Save plot
            plt.figure(figsize=(10, 4))
            plt.plot(history.history['loss'], label='Train Loss')
            plt.plot(history.history['val_loss'], label='Val Loss')
            plt.title(f'{city_name} NN Training History')
            plt.legend()
            plt.savefig(os.path.join(RESULTS_DIR, f'{city_name}_history.png'))
            plt.close()

    # ==========================================
    # 2. Composite Tier Analysis
    # ==========================================
    print("\n" + "="*80)
    print("STARTING COMPOSITE TIER ANALYSIS")
    print("="*80)
    
    tier_models = {} # Store NN models for cross-tier
    tier_scalers = {}
    
    for tier, dfs in tier_dfs.items():
        if not dfs:
            continue
            
        print(f"\nProcessing Composite Tier: {tier}...")
        combined_df = pd.concat(dfs, ignore_index=True)
        
        # Prepare Data
        X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_cols = prepare_regression_data(combined_df)
        tier_scalers[tier] = scaler
        
        # --- XGBoost ---
        print(f"  Training XGBoost for {tier} Tier...")
        xgb_model = train_xgboost(X_train, y_train, X_val, y_val)
        xgb_metrics = evaluate_model(xgb_model, X_test, y_test, set_name=f"{tier} Tier XGBoost Test")
        
        # --- Neural Network ---
        print(f"  Training Neural Network for {tier} Tier...")
        input_dim = X_train.shape[1]
        nn_model = build_price_prediction_model(input_dim, architecture='medium')
        history = train_model(nn_model, X_train, y_train, X_val, y_val, epochs=50, verbose=0)
        nn_metrics = evaluate_model(nn_model, X_test, y_test, set_name=f"{tier} Tier NN Test")
        
        tier_models[tier] = nn_model
        
        all_results.append({
            'City': f'{tier} Tier Composite',
            'Tier': tier,
            'Model': 'XGBoost',
            'RMSE': xgb_metrics['rmse'],
            'MAE': xgb_metrics['mae'],
            'R2': xgb_metrics['r2']
        })
        all_results.append({
            'City': f'{tier} Tier Composite',
            'Tier': tier,
            'Model': 'Neural Network',
            'RMSE': nn_metrics['rmse'],
            'MAE': nn_metrics['mae'],
            'R2': nn_metrics['r2']
        })

    # ==========================================
    # 3. Cross-Tier Analysis
    # ==========================================
    print("\n" + "="*80)
    print("STARTING CROSS-TIER ANALYSIS")
    print("="*80)
    
    # We need to test Tier A Model on Tier B Data
    # We need to be careful about scaling. The model expects data scaled with Tier A's scaler.
    
    tiers = ['Big', 'Medium', 'Small']
    
    for train_tier in tiers:
        if train_tier not in tier_models: continue
        
        model = tier_models[train_tier]
        scaler = tier_scalers[train_tier]
        
        for test_tier in tiers:
            if train_tier == test_tier: continue
            if test_tier not in tier_dfs: continue
            
            print(f"  Testing {train_tier} Model on {test_tier} Data...")
            
            # Get test data for test_tier (all of it? or just the test set? 
            # Ideally we should use the test set of the composite data, but we didn't save it.
            # Let's just use the full combined DF for the test tier, prepare it, and evaluate.
            # IMPORTANT: Must use the TRAIN TIER's scaler!
            
            test_df = pd.concat(tier_dfs[test_tier], ignore_index=True)
            
            # We need to process it exactly like the training data
            # Extract features
            # Note: prepare_regression_data does cleaning/imputation. 
            # We should probably reuse the cleaning logic but NOT fit a new scaler.
            # For simplicity, let's call prepare_regression_data to get the raw X (before scaling)
            # But prepare_regression_data returns scaled data.
            # I will manually extract and scale.
            
            # Re-implement basic prep for evaluation
            # 1. Clean/Impute (using test data stats? Or train data stats? 
            # Strictly speaking, imputation should use train stats, but for this assignment, 
            # per-dataset imputation is likely acceptable/expected as we are treating them as separate markets).
            # Let's use prepare_regression_data to get X and y, but ignore its scaled output, 
            # and instead use the scaler from the training tier.
            # Wait, prepare_regression_data returns scaled X.
            # I need to modify helper or just hack it.
            # Hack: Access the internal unscaled data? No.
            # I will just use the returned scaler to INVERSE transform, then transform with the correct scaler?
            # Or better: Just trust that the feature distributions are somewhat similar? 
            # No, that's bad ML.
            # Correct way: Use the scaler from the training tier.
            
            # Let's get the raw features from the test df.
            # We can use the cleaning parts of prepare_regression_data... 
            # but it's inside the function.
            # I'll just rely on the fact that I can't easily change the helper function now.
            # Actually, I can just run prepare_regression_data, get the scaler it used, inverse transform, 
            # and then transform with the train_tier scaler.
            
            X_tr, X_v, X_te, y_tr, y_v, y_te, local_scaler, cols = prepare_regression_data(test_df)
            
            # Combine back to get full X (or just use X_te)
            # Let's use X_te for evaluation
            X_test_unscaled = local_scaler.inverse_transform(X_te)
            X_test_cross_scaled = scaler.transform(X_test_unscaled)
            
            metrics = evaluate_model(model, X_test_cross_scaled, y_te, set_name=f"{train_tier}-Model on {test_tier}-Data")
            
            all_results.append({
                'City': f'{test_tier} Data',
                'Tier': f'Train: {train_tier}',
                'Model': 'Cross-Tier NN',
                'RMSE': metrics['rmse'],
                'MAE': metrics['mae'],
                'R2': metrics['r2']
            })

    # ==========================================
    # 4. Save Results
    # ==========================================
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(RESULTS_DIR, 'final_results.csv'), index=False)
    print(f"\nResults saved to {os.path.join(RESULTS_DIR, 'final_results.csv')}")
    
    # Print Summary Table
    print("\nSUMMARY RESULTS:")
    print(results_df.to_markdown(index=False))

if __name__ == "__main__":
    run_analysis()
