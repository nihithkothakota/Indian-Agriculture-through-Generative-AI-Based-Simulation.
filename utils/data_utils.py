"""
Data utilities for agricultural simulation and analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgriculturalDataProcessor:
    """Process and validate agricultural data."""
    
    def __init__(self):
        self.scalers = {}
        self.label_encoders = {}
        self.feature_columns = []
        self.target_column = 'yield_kg_per_acre'
        
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate agricultural data for required columns and data types.
        
        Args:
            df: Input DataFrame
            
        Returns:
            bool: True if valid, False otherwise
        """
        required_columns = [
            'soil_type', 'crop_type', 'rainfall_mm', 'temperature_C',
            'fertilizer_kg', 'pesticide_ml', 'yield_kg_per_acre'
        ]
        
        # Check if all required columns exist
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            return False
            
        # Validate data types
        expected_types = {
            'soil_type': 'object',
            'crop_type': 'object', 
            'rainfall_mm': 'float64',
            'temperature_C': 'float64',
            'fertilizer_kg': 'float64',
            'pesticide_ml': 'float64',
            'yield_kg_per_acre': 'float64'
        }
        
        for col, expected_type in expected_types.items():
            if df[col].dtype != expected_type:
                logger.warning(f"Column {col} has type {df[col].dtype}, expected {expected_type}")
                
        # Validate value ranges
        if (df['rainfall_mm'] < 0).any():
            logger.error("Rainfall cannot be negative")
            return False
            
        if (df['temperature_C'] < -50).any() or (df['temperature_C'] > 60).any():
            logger.warning("Temperature values seem unrealistic")
            
        if (df['yield_kg_per_acre'] < 0).any():
            logger.error("Yield cannot be negative")
            return False
            
        return True
    
    def preprocess_data(self, df: pd.DataFrame, fit_scalers: bool = True) -> pd.DataFrame:
        """
        Preprocess agricultural data for ML models.
        
        Args:
            df: Input DataFrame
            fit_scalers: Whether to fit new scalers or use existing ones
            
        Returns:
            pd.DataFrame: Preprocessed DataFrame
        """
        df_processed = df.copy()
        
        # Handle missing values
        df_processed = self._handle_missing_values(df_processed)
        
        # Encode categorical variables
        categorical_columns = ['soil_type', 'crop_type']
        for col in categorical_columns:
            if col in df_processed.columns:
                df_processed = self._encode_categorical(df_processed, col, fit_scalers)
        
        # Scale numerical features
        numerical_columns = ['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml']
        for col in numerical_columns:
            if col in df_processed.columns:
                df_processed = self._scale_numerical(df_processed, col, fit_scalers)
        
        return df_processed
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        # For numerical columns, use median
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                logger.info(f"Filled missing values in {col} with median: {median_val}")
        
        # For categorical columns, use mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0]
                df[col].fillna(mode_val, inplace=True)
                logger.info(f"Filled missing values in {col} with mode: {mode_val}")
        
        return df
    
    def _encode_categorical(self, df: pd.DataFrame, column: str, fit: bool = True) -> pd.DataFrame:
        """Encode categorical variables using LabelEncoder."""
        if fit or column not in self.label_encoders:
            self.label_encoders[column] = LabelEncoder()
            df[column] = self.label_encoders[column].fit_transform(df[column])
        else:
            df[column] = self.label_encoders[column].transform(df[column])
        
        return df
    
    def _scale_numerical(self, df: pd.DataFrame, column: str, fit: bool = True) -> pd.DataFrame:
        """Scale numerical variables using StandardScaler."""
        if fit or column not in self.scalers:
            self.scalers[column] = StandardScaler()
            df[column] = self.scalers[column].fit_transform(df[[column]])
        else:
            df[column] = self.scalers[column].transform(df[[column]])
        
        return df
    
    def generate_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate sample agricultural data for testing and development.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            pd.DataFrame: Generated sample data
        """
        np.random.seed(42)
        
        # Define possible values
        soil_types = ['clay', 'loam', 'sandy', 'silt']
        crop_types = ['wheat', 'rice', 'maize', 'cotton', 'sugarcane']
        
        data = {
            'soil_type': np.random.choice(soil_types, n_samples),
            'crop_type': np.random.choice(crop_types, n_samples),
            'rainfall_mm': np.random.normal(800, 200, n_samples),
            'temperature_C': np.random.normal(25, 8, n_samples),
            'fertilizer_kg': np.random.uniform(50, 300, n_samples),
            'pesticide_ml': np.random.uniform(0, 100, n_samples),
        }
        
        # Generate yield based on a simple model
        base_yield = 2000  # kg per acre
        rainfall_factor = data['rainfall_mm'] / 800
        temp_factor = 1 - 0.02 * abs(data['temperature_C'] - 25)
        fertilizer_factor = 1 + 0.001 * data['fertilizer_kg']
        
        data['yield_kg_per_acre'] = (
            base_yield * rainfall_factor * temp_factor * fertilizer_factor +
            np.random.normal(0, 200, n_samples)
        )
        
        # Ensure positive yields
        data['yield_kg_per_acre'] = np.maximum(data['yield_kg_per_acre'], 100)
        
        return pd.DataFrame(data)


def load_agricultural_data(file_path: str) -> pd.DataFrame:
    """
    Load agricultural data from file.
    
    Args:
        file_path: Path to the data file
        
    Returns:
        pd.DataFrame: Loaded data
    """
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")
        
        logger.info(f"Loaded data from {file_path}: {df.shape}")
        return df
        
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {e}")
        raise


def save_agricultural_data(df: pd.DataFrame, file_path: str) -> None:
    """
    Save agricultural data to file.
    
    Args:
        df: DataFrame to save
        file_path: Path to save the file
    """
    try:
        if file_path.endswith('.csv'):
            df.to_csv(file_path, index=False)
        elif file_path.endswith('.xlsx'):
            df.to_excel(file_path, index=False)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")
        
        logger.info(f"Saved data to {file_path}")
        
    except Exception as e:
        logger.error(f"Error saving data to {file_path}: {e}")
        raise 


def generate_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Generate sample agricultural data for testing and development (standalone function).
    Args:
        n_samples: Number of samples to generate
    Returns:
        pd.DataFrame: Generated sample data
    """
    np.random.seed(42)
    soil_types = ['clay', 'loam', 'sandy', 'silt']
    crop_types = ['wheat', 'rice', 'maize', 'cotton', 'sugarcane']
    data = {
        'soil_type': np.random.choice(soil_types, n_samples),
        'crop_type': np.random.choice(crop_types, n_samples),
        'rainfall_mm': np.random.normal(800, 200, n_samples),
        'temperature_C': np.random.normal(25, 8, n_samples),
        'fertilizer_kg': np.random.uniform(50, 300, n_samples),
        'pesticide_ml': np.random.uniform(0, 100, n_samples),
    }
    base_yield = 2000
    rainfall_factor = data['rainfall_mm'] / 800
    temp_factor = 1 - 0.02 * np.abs(data['temperature_C'] - 25)
    fertilizer_factor = 1 + 0.001 * data['fertilizer_kg']
    data['yield_kg_per_acre'] = (
        base_yield * rainfall_factor * temp_factor * fertilizer_factor +
        np.random.normal(0, 200, n_samples)
    )
    data['yield_kg_per_acre'] = np.maximum(data['yield_kg_per_acre'], 100)
    return pd.DataFrame(data) 