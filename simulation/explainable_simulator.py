"""
Explainable Agricultural Simulation Engine with SHAP and LIME integration.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ExplanationResult:
    """Container for explanation results."""
    feature_importance: Dict[str, float]
    shap_values: np.ndarray
    shap_base_value: float
    lime_explanation: Any
    global_importance: pd.DataFrame
    local_importance: Dict[str, float]


class ExplainableAgriculturalSimulator:
    """
    Explainable agricultural simulator with SHAP and LIME integration.
    """
    
    def __init__(self, model_type: str = 'xgboost'):
        self.model_type = model_type
        self.yield_model = None
        self.environmental_model = None
        self.explainer = None
        self.lime_explainer = None
        self.feature_names = None
        self.is_trained = False
        
    def train_models(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Train explainable yield and environmental impact prediction models.
        
        Args:
            data: Training data with features and targets
            
        Returns:
            Dict containing training metrics
        """
        # Prepare features and targets
        feature_columns = ['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml']
        target_columns = ['yield_kg_per_acre']
        
        self.feature_names = feature_columns
        
        X = data[feature_columns].values
        y_yield = data[target_columns].values.ravel()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_yield, test_size=0.2, random_state=42
        )
        
        # Train yield prediction model
        if self.model_type == 'xgboost':
            self.yield_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                verbosity=0
            )
        else:
            self.yield_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        
        self.yield_model.fit(X_train, y_train)
        
        # Calculate environmental impact (simplified model)
        y_env = self._calculate_environmental_impact(data)
        
        # Train environmental impact model
        X_train_env, X_test_env, y_train_env, y_test_env = train_test_split(
            X, y_env, test_size=0.2, random_state=42
        )
        
        if self.model_type == 'xgboost':
            self.environmental_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                verbosity=0
            )
        else:
            self.environmental_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        
        self.environmental_model.fit(X_train_env, y_train_env)
        
        # Initialize SHAP explainer
        self._initialize_shap_explainer(X_train)
        
        # Initialize LIME explainer
        self._initialize_lime_explainer(X_train)
        
        # Calculate metrics
        y_pred = self.yield_model.predict(X_test)
        env_pred = self.environmental_model.predict(X_test_env)
        
        metrics = {
            'yield_r2': r2_score(y_test, y_pred),
            'yield_rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'environmental_r2': r2_score(y_test_env, env_pred),
            'environmental_rmse': np.sqrt(mean_squared_error(y_test_env, env_pred))
        }
        
        self.is_trained = True
        logger.info(f"Explainable models trained successfully. Metrics: {metrics}")
        
        return metrics
    
    def _initialize_shap_explainer(self, X_train: np.ndarray):
        """Initialize SHAP explainer for the yield model."""
        if self.model_type == 'xgboost':
            self.explainer = shap.TreeExplainer(self.yield_model)
        else:
            self.explainer = shap.KernelExplainer(
                self.yield_model.predict, 
                shap.sample(X_train, 100)
            )
    
    def _initialize_lime_explainer(self, X_train: np.ndarray):
        """Initialize LIME explainer for the yield model."""
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train,
            feature_names=self.feature_names,
            class_names=['yield'],
            mode='regression'
        )
    
    def _calculate_environmental_impact(self, data: pd.DataFrame) -> np.ndarray:
        """
        Calculate environmental impact score based on inputs.
        Lower score = better environmental impact.
        """
        # Simplified environmental impact calculation
        fertilizer_impact = data['fertilizer_kg'] * 0.1  # Nitrate leaching
        pesticide_impact = data['pesticide_ml'] * 0.2    # Chemical pollution
        water_impact = np.where(data['rainfall_mm'] < 600, 50, 0)  # Water stress
        
        total_impact = fertilizer_impact + pesticide_impact + water_impact
        return total_impact.values
    
    def simulate_scenario_with_explanation(
        self,
        rainfall_mm: float,
        temperature_C: float,
        fertilizer_kg: float,
        pesticide_ml: float,
        soil_type: str = 'loam',
        crop_type: str = 'wheat'
    ) -> Tuple[Dict[str, Any], ExplanationResult]:
        """
        Simulate a single agricultural scenario with explanations.
        
        Args:
            rainfall_mm: Rainfall in mm
            temperature_C: Temperature in Celsius
            fertilizer_kg: Fertilizer amount in kg
            pesticide_ml: Pesticide amount in ml
            soil_type: Type of soil
            crop_type: Type of crop
            
        Returns:
            Tuple of (simulation_results, explanation_results)
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before simulation")
        
        # Prepare input features
        features = np.array([[rainfall_mm, temperature_C, fertilizer_kg, pesticide_ml]])
        
        # Get predictions
        predicted_yield = self.yield_model.predict(features)[0]
        environmental_impact = self.environmental_model.predict(features)[0]
        
        # Calculate additional metrics
        water_efficiency = predicted_yield / max(rainfall_mm, 1)  # kg/mm
        fertilizer_efficiency = predicted_yield / max(fertilizer_kg, 1)  # kg/kg
        cost_benefit = self._calculate_cost_benefit(
            predicted_yield, fertilizer_kg, pesticide_ml
        )
        
        # Generate explanations
        explanation_result = self._generate_explanations(features[0])
        
        simulation_result = {
            'scenario': {
                'rainfall_mm': rainfall_mm,
                'temperature_C': temperature_C,
                'fertilizer_kg': fertilizer_kg,
                'pesticide_ml': pesticide_ml,
                'soil_type': soil_type,
                'crop_type': crop_type
            },
            'predictions': {
                'yield_kg_per_acre': predicted_yield,
                'environmental_impact_score': environmental_impact
            },
            'efficiency_metrics': {
                'water_efficiency_kg_per_mm': water_efficiency,
                'fertilizer_efficiency_kg_per_kg': fertilizer_efficiency,
                'cost_benefit_ratio': cost_benefit
            }
        }
        
        return simulation_result, explanation_result
    
    def _generate_explanations(self, features: np.ndarray) -> ExplanationResult:
        """Generate SHAP and LIME explanations for a given feature vector."""
        
        # SHAP explanations
        if self.model_type == 'xgboost':
            shap_values = self.explainer.shap_values(features.reshape(1, -1))
            base_value = self.explainer.expected_value
        else:
            shap_values = self.explainer.shap_values(features.reshape(1, -1))
            base_value = self.explainer.expected_value
        
        # Feature importance from SHAP
        feature_importance = dict(zip(self.feature_names, np.abs(shap_values[0])))
        
        # LIME explanations
        lime_explanation = self.lime_explainer.explain_instance(
            features, 
            self.yield_model.predict,
            num_features=len(self.feature_names)
        )
        
        # Global importance (using SHAP on training data)
        if hasattr(self.explainer, 'shap_values'):
            # For tree-based models, we can get global importance
            if self.model_type == 'xgboost':
                global_shap_values = self.explainer.shap_values(
                    shap.sample(self.explainer.data, 100)
                )
                global_importance = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': np.abs(global_shap_values).mean(axis=0)
                }).sort_values('importance', ascending=False)
            else:
                global_importance = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': np.abs(shap_values[0])
                }).sort_values('importance', ascending=False)
        else:
            global_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': np.abs(shap_values[0])
            }).sort_values('importance', ascending=False)
        
        # Local importance (for this specific prediction)
        local_importance = dict(zip(self.feature_names, np.abs(shap_values[0])))
        
        return ExplanationResult(
            feature_importance=feature_importance,
            shap_values=shap_values,
            shap_base_value=base_value,
            lime_explanation=lime_explanation,
            global_importance=global_importance,
            local_importance=local_importance
        )
    
    def _calculate_cost_benefit(
        self,
        yield_kg: float,
        fertilizer_kg: float,
        pesticide_ml: float
    ) -> float:
        """Calculate cost-benefit ratio."""
        # Simplified cost calculation
        fertilizer_cost = fertilizer_kg * 50  # Rs 50 per kg
        pesticide_cost = pesticide_ml * 0.5   # Rs 0.5 per ml
        total_cost = fertilizer_cost + pesticide_cost
        
        # Revenue calculation (simplified)
        revenue = yield_kg * 25  # Rs 25 per kg
        
        if total_cost == 0:
            return float('inf') if revenue > 0 else 0
        
        return revenue / total_cost
    
    def get_global_feature_importance(self) -> pd.DataFrame:
        """Get global feature importance across all training data."""
        if not self.is_trained:
            raise ValueError("Models must be trained first")
        
        # Use SHAP to get global importance
        if self.model_type == 'xgboost':
            # For XGBoost, we can use the built-in feature importance
            importance = self.yield_model.feature_importances_
        else:
            # For Random Forest, use SHAP values
            sample_data = shap.sample(self.explainer.data, 100)
            shap_values = self.explainer.shap_values(sample_data)
            importance = np.abs(shap_values).mean(axis=0)
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def explain_optimization_decision(
        self,
        scenarios: List[Dict[str, Any]],
        optimal_scenario: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Explain why a particular scenario was chosen as optimal.
        
        Args:
            scenarios: List of all simulated scenarios
            optimal_scenario: The chosen optimal scenario
            
        Returns:
            Explanation of the optimization decision
        """
        # Convert scenarios to DataFrame for analysis
        scenario_df = pd.DataFrame(scenarios)
        
        # Get feature values for optimal scenario
        optimal_features = np.array([
            optimal_scenario['scenario']['rainfall_mm'],
            optimal_scenario['scenario']['temperature_C'],
            optimal_scenario['scenario']['fertilizer_kg'],
            optimal_scenario['scenario']['pesticide_ml']
        ])
        
        # Generate explanation for optimal scenario
        explanation = self._generate_explanations(optimal_features)
        
        # Analyze why this scenario is optimal
        optimal_yield = optimal_scenario['predictions']['yield_kg_per_acre']
        avg_yield = scenario_df['predictions'].apply(lambda x: x['yield_kg_per_acre']).mean()
        
        # Find scenarios with similar features but different outcomes
        similar_scenarios = []
        for scenario in scenarios:
            if scenario != optimal_scenario:
                features = np.array([
                    scenario['scenario']['rainfall_mm'],
                    scenario['scenario']['temperature_C'],
                    scenario['scenario']['fertilizer_kg'],
                    scenario['scenario']['pesticide_ml']
                ])
                
                # Calculate similarity (Euclidean distance)
                distance = np.linalg.norm(optimal_features - features)
                if distance < 100:  # Threshold for similarity
                    similar_scenarios.append({
                        'scenario': scenario,
                        'distance': distance,
                        'yield_diff': optimal_yield - scenario['predictions']['yield_kg_per_acre']
                    })
        
        return {
            'optimal_explanation': explanation,
            'yield_improvement': optimal_yield - avg_yield,
            'similar_scenarios': similar_scenarios,
            'key_differentiators': self._identify_key_differentiators(optimal_scenario, scenarios)
        }
    
    def _identify_key_differentiators(
        self,
        optimal_scenario: Dict[str, Any],
        scenarios: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Identify key features that differentiate the optimal scenario."""
        optimal_features = optimal_scenario['scenario']
        
        # Calculate feature statistics across all scenarios
        feature_stats = {}
        for feature in ['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml']:
            values = [s['scenario'][feature] for s in scenarios]
            feature_stats[feature] = {
                'optimal_value': optimal_features[feature],
                'mean': np.mean(values),
                'std': np.std(values),
                'percentile': np.percentile(values, 90),  # How extreme is the optimal value
                'z_score': (optimal_features[feature] - np.mean(values)) / np.std(values)
            }
        
        # Identify most distinctive features
        distinctive_features = []
        for feature, stats in feature_stats.items():
            if abs(stats['z_score']) > 1.0:  # More than 1 standard deviation from mean
                distinctive_features.append({
                    'feature': feature,
                    'optimal_value': stats['optimal_value'],
                    'mean_value': stats['mean'],
                    'z_score': stats['z_score'],
                    'significance': 'High' if abs(stats['z_score']) > 2.0 else 'Medium'
                })
        
        return {
            'feature_statistics': feature_stats,
            'distinctive_features': sorted(distinctive_features, 
                                        key=lambda x: abs(x['z_score']), 
                                        reverse=True)
        }


class ExplainableScenarioAnalyzer:
    """Analyzer for explainable scenario comparison and optimization."""
    
    def __init__(self, simulator: ExplainableAgriculturalSimulator):
        self.simulator = simulator
    
    def analyze_scenario_comparison(
        self,
        scenarios: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Analyze and explain differences between scenarios.
        
        Args:
            scenarios: List of simulation results
            
        Returns:
            Analysis results with explanations
        """
        if not scenarios:
            return {}
        
        # Convert to DataFrame for analysis
        scenario_df = pd.DataFrame(scenarios)
        
        # Get feature values
        feature_data = []
        for scenario in scenarios:
            feature_data.append([
                scenario['scenario']['rainfall_mm'],
                scenario['scenario']['temperature_C'],
                scenario['scenario']['fertilizer_kg'],
                scenario['scenario']['pesticide_ml']
            ])
        
        feature_df = pd.DataFrame(feature_data, columns=self.simulator.feature_names)
        
        # Add predictions
        feature_df['yield'] = [s['predictions']['yield_kg_per_acre'] for s in scenarios]
        feature_df['environmental_impact'] = [s['predictions']['environmental_impact_score'] for s in scenarios]
        
        # Generate explanations for each scenario
        explanations = []
        for i, features in enumerate(feature_data):
            explanation = self.simulator._generate_explanations(np.array(features))
            explanations.append(explanation)
        
        # Analyze feature importance patterns
        importance_patterns = self._analyze_importance_patterns(explanations)
        
        # Find scenarios with similar features but different outcomes
        similar_but_different = self._find_similar_but_different_scenarios(scenarios)
        
        return {
            'scenario_data': feature_df,
            'explanations': explanations,
            'importance_patterns': importance_patterns,
            'similar_but_different': similar_but_different,
            'feature_correlations': feature_df.corr()
        }
    
    def _analyze_importance_patterns(
        self,
        explanations: List[ExplanationResult]
    ) -> Dict[str, Any]:
        """Analyze patterns in feature importance across scenarios."""
        importance_matrix = []
        for exp in explanations:
            importance_matrix.append(list(exp.feature_importance.values()))
        
        importance_df = pd.DataFrame(
            importance_matrix, 
            columns=self.simulator.feature_names
        )
        
        return {
            'mean_importance': importance_df.mean().to_dict(),
            'std_importance': importance_df.std().to_dict(),
            'importance_correlation': importance_df.corr(),
            'importance_variability': importance_df.var().to_dict()
        }
    
    def _find_similar_but_different_scenarios(
        self,
        scenarios: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Find scenarios with similar features but different outcomes."""
        similar_pairs = []
        
        for i, scenario1 in enumerate(scenarios):
            for j, scenario2 in enumerate(scenarios[i+1:], i+1):
                # Calculate feature similarity
                features1 = np.array([
                    scenario1['scenario']['rainfall_mm'],
                    scenario1['scenario']['temperature_C'],
                    scenario1['scenario']['fertilizer_kg'],
                    scenario1['scenario']['pesticide_ml']
                ])
                
                features2 = np.array([
                    scenario2['scenario']['rainfall_mm'],
                    scenario2['scenario']['temperature_C'],
                    scenario2['scenario']['fertilizer_kg'],
                    scenario2['scenario']['pesticide_ml']
                ])
                
                feature_distance = np.linalg.norm(features1 - features2)
                yield_difference = abs(
                    scenario1['predictions']['yield_kg_per_acre'] - 
                    scenario2['predictions']['yield_kg_per_acre']
                )
                
                # If features are similar but yields are different
                if feature_distance < 50 and yield_difference > 500:
                    similar_pairs.append({
                        'scenario1': scenario1,
                        'scenario2': scenario2,
                        'feature_distance': feature_distance,
                        'yield_difference': yield_difference,
                        'key_differences': self._identify_key_differences(features1, features2)
                    })
        
        return similar_pairs
    
    def _identify_key_differences(
        self,
        features1: np.ndarray,
        features2: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Identify key differences between two feature vectors."""
        differences = []
        for i, (f1, f2) in enumerate(zip(features1, features2)):
            diff = abs(f1 - f2)
            if diff > 0:
                differences.append({
                    'feature': self.simulator.feature_names[i],
                    'value1': f1,
                    'value2': f2,
                    'difference': diff,
                    'percentage_diff': (diff / max(f1, f2)) * 100
                })
        
        return sorted(differences, key=lambda x: x['percentage_diff'], reverse=True) 