import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import re

def prepare_regression_data(df, test_size=0.15, val_size=0.15, random_state=42):
    """
    Prepare train/test/validation splits for regression with defensive checks.

    Args:
        df: Input dataframe
        test_size: Proportion for test set (default 0.15)
        val_size: Proportion for validation set (default 0.15)
        random_state: Random seed for reproducibility

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_columns
    """

    # Make a copy to avoid modifying original
    df_clean = df.copy()

    print("=" * 60)
    print("DATA PREPARATION REPORT")
    print("=" * 60)
    print(f"Initial dataset shape: {df_clean.shape}")

    # ===== DEFENSIVE CHECK 1: Verify required columns exist =====
    # Note: 'price' is handled separately as target
    # We check for EITHER bathrooms_text OR bathrooms
    required_columns = ['accommodates', 'bedrooms', 'beds',
                       'review_scores_rating', 'review_scores_accuracy',
                       'review_scores_cleanliness', 'review_scores_checkin',
                       'review_scores_communication', 'review_scores_location',
                       'review_scores_value', 'number_of_reviews',
                       'availability_365', 'minimum_nights', 'maximum_nights', 'price']

    missing_cols = [col for col in required_columns if col not in df_clean.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    if 'bathrooms_text' not in df_clean.columns and 'bathrooms' not in df_clean.columns:
         raise ValueError("Missing both 'bathrooms_text' and 'bathrooms' columns")

    print(f"✓ All required columns present")

    # ===== CLEAN PRICE (TARGET VARIABLE) =====
    def clean_price(price_str):
        """Convert '$66.00' to 66.0"""
        if pd.isna(price_str):
            return np.nan
        if isinstance(price_str, (int, float)):
            return float(price_str)
        # Remove $, commas, and convert to float
        cleaned = re.sub(r'[$,]', '', str(price_str))
        try:
            return float(cleaned)
        except:
            return np.nan

    df_clean['price'] = df_clean['price'].apply(clean_price)
    print(f"\\n✓ Cleaned price column")
    print(f"  Price range: ${df_clean['price'].min():.2f} - ${df_clean['price'].max():.2f}")

    # ===== CLEAN BATHROOMS =====
    # Try to use 'bathrooms' column first if it exists
    if 'bathrooms' in df_clean.columns:
        df_clean['bathrooms_numeric'] = pd.to_numeric(df_clean['bathrooms'], errors='coerce')
    else:
        df_clean['bathrooms_numeric'] = np.nan

    def extract_bathroom_count(bath_text):
        """Extract numeric value from '1 shared bath', '2 baths', etc."""
        if pd.isna(bath_text):
            return np.nan
        # Extract first number from string
        # FIXED REGEX: single backslash for digit
        match = re.search(r'(\d+\.?\d*)', str(bath_text))
        if match:
            return float(match.group(1))
        return np.nan

    # Fill missing bathrooms_numeric using bathrooms_text
    mask = df_clean['bathrooms_numeric'].isnull()
    if mask.any() and 'bathrooms_text' in df_clean.columns:
        print(f"  Filling {mask.sum()} missing bathrooms from text...")
        df_clean.loc[mask, 'bathrooms_numeric'] = df_clean.loc[mask, 'bathrooms_text'].apply(extract_bathroom_count)
    
    print(f"✓ Converted bathrooms to numeric")

    # ===== DEFENSIVE CHECK 2: Drop rows with missing target =====
    initial_rows = len(df_clean)
    df_clean = df_clean.dropna(subset=['price'])
    dropped_target = initial_rows - len(df_clean)
    if dropped_target > 0:
        print(f"\\n⚠ Dropped {dropped_target} rows with missing price")

    # ===== DEFENSIVE CHECK 3: Remove invalid prices =====
    df_clean = df_clean[df_clean['price'] > 0]
    df_clean = df_clean[df_clean['price'] < 10000]  # Remove outliers
    print(f"✓ Filtered to valid price range (0 < price < $10,000)")
    print(f"  Remaining rows: {len(df_clean)}")

    # ===== DEFINE FEATURE COLUMNS =====
    # Base features
    base_features = ['accommodates', 'bedrooms', 'beds', 'bathrooms_numeric',
                       'review_scores_rating', 'review_scores_accuracy',
                       'review_scores_cleanliness', 'review_scores_checkin',
                       'review_scores_communication', 'review_scores_location',
                       'review_scores_value', 'number_of_reviews',
                       'availability_365', 'minimum_nights', 'maximum_nights']
    
    # Identify any additional numeric features that were passed in (for the assignment requirement)
    # We'll look for the specific ones mentioned in the plan or just all numeric ones that aren't target or ignored
    potential_extra_features = ['people_per_bedroom', 'avg_review_score', 'amenities_count', 'is_entire_home']
    extra_features = [col for col in potential_extra_features if col in df_clean.columns]
    
    feature_columns = base_features + extra_features
    print(f"\\nUsing features: {feature_columns}")

    # ===== DEFENSIVE CHECK 4: Convert to numeric and handle errors =====
    for col in feature_columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    print(f"\\n✓ Converted all features to numeric")

    # ===== DEFENSIVE CHECK 5: Report missing values =====
    print("\\nMissing values per feature:")
    missing_counts = df_clean[feature_columns].isnull().sum()
    for col, count in missing_counts.items():
        if count > 0:
            pct = (count / len(df_clean)) * 100
            print(f"  {col}: {count} ({pct:.1f}%)")

    # ===== IMPUTATION STRATEGY =====
    # For review scores: fill with median (conservative approach)
    review_cols = [col for col in feature_columns if 'review_scores' in col]
    for col in review_cols:
        median_val = df_clean[col].median()
        df_clean[col].fillna(median_val, inplace=True)

    # For other numeric features: fill with median
    for col in feature_columns:
        if col not in review_cols:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)

    print(f"\\n✓ Imputed missing values with median")

    # ===== DEFENSIVE CHECK 6: Verify no missing values remain =====
    remaining_missing = df_clean[feature_columns + ['price']].isnull().sum().sum()
    if remaining_missing > 0:
        # Just drop them if any remain (e.g. all NaNs in a column)
        print(f"⚠ Still have {remaining_missing} missing values. Dropping those rows.")
        df_clean = df_clean.dropna(subset=feature_columns + ['price'])
        # raise ValueError(f"Still have {remaining_missing} missing values after imputation!")
    print(f"✓ No missing values remaining")

    # ===== DEFENSIVE CHECK 7: Check for infinite values =====
    inf_count = np.isinf(df_clean[feature_columns + ['price']]).sum().sum()
    if inf_count > 0:
        print(f"⚠ Found {inf_count} infinite values - replacing with NaN and re-imputing")
        df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
        for col in feature_columns:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)

    # ===== PREPARE X and y =====
    X = df_clean[feature_columns].values
    y = df_clean['price'].values

    print(f"\\nFinal dataset shape: X={X.shape}, y={y.shape}")
    
    if len(X) == 0:
        raise ValueError("Dataset is empty after preprocessing!")

    # ===== SPLIT: Train / (Temp) =====
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), random_state=random_state
    )

    # ===== SPLIT: (Temp) -> Validation / Test =====
    val_ratio = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_ratio), random_state=random_state
    )

    print(f"\\nTrain/Val/Test split:")
    print(f"  Training:   {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"  Validation: {X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
    print(f"  Test:       {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

    # ===== DEFENSIVE CHECK 8: Scale features (fit on train only!) =====
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"\\n✓ Features scaled using StandardScaler (fit on training data only)")

    # ===== DEFENSIVE CHECK 9: Verify shapes match =====
    assert X_train_scaled.shape[1] == X_val_scaled.shape[1] == X_test_scaled.shape[1]
    assert len(y_train) == len(X_train_scaled)
    assert len(y_val) == len(X_val_scaled)
    assert len(y_test) == len(X_test_scaled)

    print(f"✓ All shape validations passed")
    print("=" * 60)

    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler, feature_columns


def build_price_prediction_model(input_dim, architecture='medium'):
    """
    Build a neural network for price prediction.

    Args:
        input_dim: Number of input features
        architecture: 'simple', 'medium', or 'deep'

    Returns:
        Compiled Keras model
    """

    model = keras.Sequential(name='AirbnbPricePredictor')

    if architecture == 'simple':
        # Simple: [64, 32]
        model.add(layers.Dense(64, activation='relu', input_shape=(input_dim,),
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_1'))
        model.add(layers.Dropout(0.2, name='dropout_1'))

        model.add(layers.Dense(32, activation='relu',
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_2'))
        model.add(layers.Dropout(0.2, name='dropout_2'))

    elif architecture == 'medium':
        # Medium: [128, 64, 32]
        model.add(layers.Dense(128, activation='relu', input_shape=(input_dim,),
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_1'))
        model.add(layers.Dropout(0.25, name='dropout_1'))

        model.add(layers.Dense(64, activation='relu',
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_2'))
        model.add(layers.Dropout(0.25, name='dropout_2'))

        model.add(layers.Dense(32, activation='relu',
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_3'))
        model.add(layers.Dropout(0.2, name='dropout_3'))

    elif architecture == 'deep':
        # Deep: [256, 128, 64, 32]
        model.add(layers.Dense(256, activation='relu', input_shape=(input_dim,),
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_1'))
        model.add(layers.Dropout(0.3, name='dropout_1'))

        model.add(layers.Dense(128, activation='relu',
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_2'))
        model.add(layers.Dropout(0.3, name='dropout_2'))

        model.add(layers.Dense(64, activation='relu',
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_3'))
        model.add(layers.Dropout(0.25, name='dropout_3'))

        model.add(layers.Dense(32, activation='relu',
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden_4'))
        model.add(layers.Dropout(0.2, name='dropout_4'))

    # OUTPUT LAYER: Single neuron with LINEAR activation for regression
    model.add(layers.Dense(1, activation='linear', name='output'))

    # COMPILE with appropriate loss for regression
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mean_squared_error',  # MSE for regression
        metrics=['mae', 'mse']  # Track both MAE and MSE
    )

    return model


def train_model(model, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, verbose=1):
    """
    Train the model with callbacks for early stopping and learning rate reduction.

    Args:
        model: Compiled Keras model
        X_train, y_train: Training data
        X_val, y_val: Validation data
        epochs: Maximum number of epochs
        batch_size: Batch size for training
        verbose: Verbosity level

    Returns:
        history: Training history
    """

    # CALLBACK 1: Early Stopping - stop if validation loss doesn't improve
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=15,  # Wait 15 epochs before stopping
        restore_best_weights=True,  # Restore best model
        verbose=1
    )

    # CALLBACK 2: Reduce learning rate when validation loss plateaus
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,  # Reduce LR by half
        patience=7,  # Wait 7 epochs before reducing
        min_lr=1e-7,
        verbose=1
    )

    print("\\n" + "="*60)
    print("TRAINING NEURAL NETWORK")
    print("="*60)
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Batch size: {batch_size}")
    print(f"Max epochs: {epochs}")
    print("="*60 + "\\n")

    # TRAIN THE MODEL
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, reduce_lr],
        verbose=verbose
    )

    return history


def plot_training_history(history):
    """
    Plot training and validation loss curves.

    Args:
        history: Keras training history object
    """

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Plot 1: Loss (MSE)
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Mean Squared Error', fontsize=12)
    axes[0].set_title('Model Loss Over Time', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Plot 2: MAE
    axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Mean Absolute Error ($)', fontsize=12)
    axes[1].set_title('Mean Absolute Error Over Time', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def evaluate_model(model, X_test, y_test, set_name='Test'):
    """
    Evaluate model performance on a dataset.

    Args:
        model: Trained Keras model
        X_test, y_test: Test data
        set_name: Name of the dataset for printing
    """

    # Get predictions
    try:
        y_pred = model.predict(X_test, verbose=0).flatten()
    except TypeError:
        y_pred = model.predict(X_test).flatten()

    # Calculate metrics
    mse = np.mean((y_test - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_test - y_pred))
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    # R² score
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    print("\\n" + "="*60)
    print(f"{set_name.upper()} SET PERFORMANCE")
    print("="*60)
    print(f"Mean Squared Error (MSE):     ${mse:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"Mean Absolute Error (MAE):      ${mae:,.2f}")
    print(f"Mean Absolute % Error (MAPE):   {mape:.2f}%")
    print(f"R² Score:                       {r2:.4f}")
    print("="*60)

    return {'mse': mse, 'rmse': rmse, 'mae': mae, 'mape': mape, 'r2': r2}
