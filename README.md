# Bakeoff! XGBoost vs Neural Networks Across City Markets

### Project Overview
This project performs a comprehensive comparison between XGBoost (Gradient Boosting) and Deep Neural Networks (MLP) for predicting Airbnb listing prices across 12 diverse city markets. The analysis is stratified into three tiers: Big Cities, Medium Cities, and Small Cities.

### Objectives
1.  **Implement Neural Networks**: Using Keras/TensorFlow with Dense layers.
2.  **Stratified Comparison**: Analyze performance across city sizes.
3.  **Market Generalization**: Test model robustness across different markets.
4.  **Feature Engineering**: Create and evaluate additional features.

### Instructions to Run the Code
1.  **Prerequisites**: Ensure you have Python 3.9+ and the following libraries installed:
    ```bash
    pip install pandas numpy tensorflow xgboost scikit-learn matplotlib seaborn
    ```
2.  **Data**: The dataset is expected to be in the `Dataset` folder. The files should be named as `[CityName]listings.csv.gz` (e.g., `NewYorkCitylistings.csv.gz`).
3.  **Execution**: Run the main analysis script:
    ```bash
    python3 analysis.py
    ```
    This script will:
    *   Process data for all 12 cities.
    *   Train XGBoost and Neural Network models for each.
    *   Perform composite tier analysis.
    *   Perform cross-tier generalization analysis.
    *   Save results to `Results/final_results.csv` and generate plots.

### Data Sources
Data was sourced from [Inside Airbnb](http://insideairbnb.com/get-the-data.html).

| City | Tier | Data Month | Listings Count |
| :--- | :--- | :--- | :--- |
| New York City | Big | Oct 2025 | ~36k |
| Los Angeles | Big | Oct 2025 | ~36k |
| San Francisco | Big | Oct 2025 | ~6k |
| Chicago | Big | Oct 2025 | ~7k |
| Austin | Medium | Oct 2025 | ~12k |
| Seattle | Medium | Oct 2025 | ~6k |
| Denver | Medium | Oct 2025 | ~4k |
| Portland | Medium | Oct 2025 | ~4k |
| Asheville | Small | Oct 2025 | ~3k |
| Santa Cruz | Small | Oct 2025 | ~1.5k |
| Salem | Small | Oct 2025 | ~0.3k |
| Columbus | Small | Oct 2025 | ~2.5k |

*(Note: Exact counts and dates may vary based on the specific download version)*

### Methodology
*   **Preprocessing**:
    *   Cleaning price and bathroom text.
    *   Imputing missing values with median.
    *   Scaling features using StandardScaler.
*   **Feature Engineering**:
    *   `people_per_bedroom`: Density metric.
    *   `avg_review_score`: Aggregate of all review scores.
    *   `amenities_count`: Number of amenities listed.
    *   `is_entire_home`: Binary flag for room type.
*   **Models**:
    *   **XGBoost**: Gradient boosting regressor with early stopping.
    *   **Neural Network**: Multi-layer Perceptron (MLP) with 3 hidden layers (128, 64, 32 units), ReLU activation, Dropout, and L2 regularization.

### Results Summary

#### Individual City Performance
*   **Big Cities**: Neural Networks consistently outperformed XGBoost across all 4 big cities (NYC, LA, SF, Chicago). Chicago showed the best overall predictability (R² ~0.70).
*   **Medium Cities**: Performance was mixed and generally lower. NN won in Austin, Seattle, and Denver, while XGBoost was better in Portland. Seattle and Denver proved difficult to predict (R² < 0.20).
*   **Small Cities**: High variance in performance.
    *   **Santa Cruz**: Excellent performance (R² ~0.74) for both models.
    *   **Salem**: Neural Network failed to converge properly (negative R²), while XGBoost performed well (R² 0.55).
    *   **Columbus**: XGBoost performed poorly (R² 0.09), while NN was strong (R² 0.57).

#### Composite Tier Analysis
*   **Big Tier**: XGBoost and NN performed similarly (R² ~0.43).
*   **Medium Tier**: NN slightly outperformed XGBoost (R² 0.40 vs 0.39).
*   **Small Tier**: XGBoost outperformed NN (R² 0.57 vs 0.50), likely due to the NN stability issues in Salem.

#### Cross-Tier Generalization
*   **Generalization is Poor**: Models trained on one tier performed significantly worse when applied to other tiers.
*   **Big to Small**: The Big Tier model generalized very poorly to Small Cities (R² 0.09), suggesting that pricing factors in major metropolises do not translate to small boutique markets.
*   **Best Transfer**: Medium Tier models generalized best to Small Cities (R² 0.30), but still lagged behind models trained specifically on Small Cities (R² 0.50).

### Conclusions
1.  **Neural Networks vs XGBoost**: Neural Networks generally offered higher predictive power in complex, data-rich environments (Big Cities). However, they were more prone to instability in smaller datasets (e.g., Salem). XGBoost proved to be a robust baseline but struggled significantly in specific markets like Columbus.
2.  **Market Differences**: The poor cross-tier generalization confirms that "Big City" pricing logic (e.g., premium for location/density) does not directly apply to "Small City" markets, which likely value different features (e.g., uniqueness, seasonality).
3.  **Data Quality**: The 100% missing `bathrooms_numeric` issue in raw data required robust text parsing to salvage a critical feature, highlighting the importance of data cleaning in real-world pipelines.
