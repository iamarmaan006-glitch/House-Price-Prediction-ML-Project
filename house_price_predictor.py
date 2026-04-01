# house_price_predictor.py
# Complete ML Project: House Price Prediction with Streamlit UI
# Run with: streamlit run house_price_predictor.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🏠 House Price Prediction App")
st.markdown("""
    This app predicts house prices using various machine learning algorithms.
    Choose different models, adjust parameters, and see real-time predictions!
""")

# Sidebar for user inputs
st.sidebar.header("⚙️ Configuration")

# Load and prepare data
@st.cache_data
def load_data():
    """Load and prepare the dataset"""
    # Create a synthetic dataset (since real data might not be available)
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'area': np.random.normal(1500, 500, n_samples),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 4, n_samples),
        'age': np.random.randint(0, 50, n_samples),
        'location_score': np.random.uniform(1, 10, n_samples),
        'garage': np.random.randint(0, 3, n_samples),
        'lot_size': np.random.normal(5000, 2000, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Generate target variable (price) with some realistic relationships
    df['price'] = (
        df['area'] * 200 +
        df['bedrooms'] * 5000 +
        df['bathrooms'] * 8000 +
        df['age'] * -1000 +
        df['location_score'] * 15000 +
        df['garage'] * 5000 +
        df['lot_size'] * 0.5 +
        np.random.normal(0, 20000, n_samples)
    )
    
    # Ensure positive prices
    df['price'] = df['price'].clip(lower=50000)
    
    return df

# Load data
df = load_data()

# Model training function
@st.cache_resource
def train_models(X_train, y_train):
    """Train multiple models and return them"""
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(),
        'Lasso Regression': Lasso(),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'SVR': SVR(),
        'KNN': KNeighborsRegressor()
    }
    
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
    
    return trained_models

# Display dataset info
with st.expander("📊 Dataset Overview", expanded=False):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Features", len(df.columns)-1)
    with col3:
        st.metric("Price Range", f"${df['price'].min():,.0f} - ${df['price'].max():,.0f}")
    
    st.dataframe(df.head(10))
    
    # Display statistics
    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

# Data visualization
with st.expander("📈 Data Visualization", expanded=False):
    tab1, tab2, tab3 = st.tabs(["Distributions", "Correlations", "Feature Relationships"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            df['price'].hist(bins=50, edgecolor='black', ax=ax)
            ax.set_title('Price Distribution')
            ax.set_xlabel('Price ($)')
            ax.set_ylabel('Frequency')
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(10, 6))
            df['area'].hist(bins=50, edgecolor='black', ax=ax)
            ax.set_title('Area Distribution')
            ax.set_xlabel('Area (sq ft)')
            ax.set_ylabel('Frequency')
            st.pyplot(fig)
    
    with tab2:
        fig, ax = plt.subplots(figsize=(12, 8))
        correlation_matrix = df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Feature Correlation Matrix')
        st.pyplot(fig)
    
    with tab3:
        feature = st.selectbox("Select feature to compare with price", df.columns[:-1])
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(df[feature], df['price'], alpha=0.5)
        ax.set_xlabel(feature)
        ax.set_ylabel('Price ($)')
        ax.set_title(f'{feature} vs Price')
        st.pyplot(fig)

# Prepare data for modeling
st.sidebar.subheader("🔧 Model Settings")

# Feature selection
features = st.sidebar.multiselect(
    "Select features for training",
    df.columns[:-1],
    default=list(df.columns[:-1])
)

test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random State", 1, 100, 42)

if features:
    X = df[features]
    y = df['price']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Feature scaling option
    scale_features = st.sidebar.checkbox("Apply Feature Scaling", True)
    
    if scale_features:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        X_train_used = X_train_scaled
        X_test_used = X_test_scaled
    else:
        X_train_used = X_train
        X_test_used = X_test
    
    # Train models
    with st.spinner("Training models... This may take a moment."):
        models = train_models(X_train_used, y_train)
    
    # Model selection
    st.sidebar.subheader("🤖 Model Selection")
    selected_model = st.sidebar.selectbox(
        "Choose a model",
        list(models.keys())
    )
    
    # Hyperparameter tuning option
    do_tuning = st.sidebar.checkbox("Enable Hyperparameter Tuning (Slower)")
    
    if do_tuning and selected_model in ['Random Forest', 'Gradient Boosting', 'SVR', 'KNN']:
        st.sidebar.write("Performing Grid Search...")
        
        if selected_model == 'Random Forest':
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5]
            }
            grid_search = GridSearchCV(
                models[selected_model], param_grid, cv=3, 
                scoring='r2', n_jobs=-1
            )
            grid_search.fit(X_train_used, y_train)
            best_model = grid_search.best_estimator_
            st.sidebar.success(f"Best params: {grid_search.best_params_}")
        else:
            best_model = models[selected_model]
    else:
        best_model = models[selected_model]
    
    # Evaluate model
    y_pred = best_model.predict(X_test_used)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Display model performance
    st.header("📊 Model Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("R² Score", f"{r2:.3f}")
    with col2:
        st.metric("RMSE", f"${rmse:,.0f}")
    with col3:
        st.metric("MAE", f"${mae:,.0f}")
    with col4:
        st.metric("Model", selected_model)
    
    # Cross-validation
    if st.checkbox("Show Cross-Validation Scores"):
        cv_scores = cross_val_score(best_model, X_train_used, y_train, cv=5, scoring='r2')
        st.write(f"Cross-validation R² scores: {cv_scores}")
        st.write(f"Mean CV R²: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
    
    # Visualization of predictions
    st.subheader("📈 Predictions vs Actual Values")
    
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    
    # Scatter plot
    ax[0].scatter(y_test, y_pred, alpha=0.5)
    ax[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax[0].set_xlabel('Actual Prices ($)')
    ax[0].set_ylabel('Predicted Prices ($)')
    ax[0].set_title(f'{selected_model}: Actual vs Predicted')
    
    # Residual plot
    residuals = y_test - y_pred
    ax[1].scatter(y_pred, residuals, alpha=0.5)
    ax[1].axhline(y=0, color='r', linestyle='--')
    ax[1].set_xlabel('Predicted Prices ($)')
    ax[1].set_ylabel('Residuals ($)')
    ax[1].set_title('Residual Plot')
    
    st.pyplot(fig)
    
    # Feature importance (for tree-based models)
    if hasattr(best_model, 'feature_importances_') and len(features) > 1:
        st.subheader("🔍 Feature Importance")
        
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(importance_df['feature'], importance_df['importance'])
        ax.set_xlabel('Features')
        ax.set_ylabel('Importance')
        ax.set_title('Feature Importance')
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    # Prediction section
    st.header("🔮 Make Predictions")
    st.markdown("Adjust the values below to predict house prices:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        input_data = {}
        for i, feature in enumerate(features):
            if feature in ['bedrooms', 'bathrooms', 'garage']:
                input_data[feature] = st.slider(
                    feature,
                    float(df[feature].min()),
                    float(df[feature].max()),
                    float(df[feature].median())
                )
            else:
                input_data[feature] = st.number_input(
                    feature,
                    value=float(df[feature].median())
                )
    
    with col2:
        st.markdown("### Current Input Values")
        for feature, value in input_data.items():
            st.write(f"**{feature}:** {value:.2f}")
    
    # Make prediction
    if st.button("🏠 Predict House Price", type="primary"):
        input_df = pd.DataFrame([input_data])
        
        if scale_features:
            input_scaled = scaler.transform(input_df)
            prediction = best_model.predict(input_scaled)[0]
        else:
            prediction = best_model.predict(input_df)[0]
        
        st.success(f"### Predicted House Price: **${prediction:,.2f}**")
        
        # Confidence interval (simple approximation)
        st.info(f"💰 Price Range Estimate: **${prediction - rmse:,.2f}** to **${prediction + rmse:,.2f}**")
    
    # Model comparison
    if st.checkbox("Compare All Models"):
        st.subheader("📊 Model Comparison")
        
        results = []
        for name, model in models.items():
            y_pred_temp = model.predict(X_test_used)
            r2_temp = r2_score(y_test, y_pred_temp)
            rmse_temp = np.sqrt(mean_squared_error(y_test, y_pred_temp))
            results.append({
                'Model': name,
                'R² Score': f"{r2_temp:.3f}",
                'RMSE': f"${rmse_temp:,.0f}"
            })
        
        comparison_df = pd.DataFrame(results)
        st.dataframe(comparison_df)
        
        # Bar plot comparison
        fig, ax = plt.subplots(figsize=(12, 6))
        models_names = [r['Model'] for r in results]
        r2_scores = [float(r['R² Score']) for r in results]
        
        bars = ax.bar(models_names, r2_scores)
        ax.set_xlabel('Models')
        ax.set_ylabel('R² Score')
        ax.set_title('Model Performance Comparison')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, score in zip(bars, r2_scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{score:.3f}', ha='center', va='bottom')
        
        st.pyplot(fig)

else:
    st.warning("Please select at least one feature for training!")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center'>
        <p>Built with ❤️ using Streamlit, Scikit-learn, and Pandas</p>
        <p>🏠 Predict house prices using multiple ML algorithms</p>
    </div>
""", unsafe_allow_html=True)