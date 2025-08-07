"""
Agricultural simulation engine for predicting yield and environmental impact.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import logging

logger = logging.getLogger(__name__)


class AgriculturalSimulator:
    """
    Simulates agricultural scenarios and predicts yield and environmental outcomes.
    """
    
    def __init__(self, model_type: str = 'random_forest'):
        self.model_type = model_type
        self.yield_model = None
        self.environmental_model = None
        self.is_trained = False
        
    def train_models(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Train yield and environmental impact prediction models.
        
        Args:
            data: Training data with features and targets
            
        Returns:
            Dict containing training metrics
        """
        # Prepare features and targets
        feature_columns = ['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml']
        target_columns = ['yield_kg_per_acre']
        
        X = data[feature_columns].values
        y_yield = data[target_columns].values.ravel()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_yield, test_size=0.2, random_state=42
        )
        
        # Train yield prediction model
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
        
        self.environmental_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.environmental_model.fit(X_train_env, y_train_env)
        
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
        logger.info(f"Models trained successfully. Metrics: {metrics}")
        
        return metrics
    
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
    
    def simulate_scenario(
        self,
        rainfall_mm: float,
        temperature_C: float,
        fertilizer_kg: float,
        pesticide_ml: float,
        soil_type: str = 'loam',
        crop_type: str = 'wheat'
    ) -> Dict[str, Any]:
        """
        Simulate a single agricultural scenario.
        
        Args:
            rainfall_mm: Rainfall in mm
            temperature_C: Temperature in Celsius
            fertilizer_kg: Fertilizer amount in kg
            pesticide_ml: Pesticide amount in ml
            soil_type: Type of soil
            crop_type: Type of crop
            
        Returns:
            Dict containing simulation results
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before simulation")
        
        # Prepare input features
        features = np.array([[rainfall_mm, temperature_C, fertilizer_kg, pesticide_ml]])
        
        # Predict yield
        predicted_yield = self.yield_model.predict(features)[0]
        
        # Predict environmental impact
        environmental_impact = self.environmental_model.predict(features)[0]
        
        # Calculate additional metrics
        water_efficiency = predicted_yield / max(rainfall_mm, 1)  # kg/mm
        fertilizer_efficiency = predicted_yield / max(fertilizer_kg, 1)  # kg/kg
        cost_benefit = self._calculate_cost_benefit(
            predicted_yield, fertilizer_kg, pesticide_ml
        )
        
        return {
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
    
    def simulate_multiple_scenarios(
        self,
        scenarios: List[Dict[str, float]]
    ) -> List[Dict[str, Any]]:
        """
        Simulate multiple agricultural scenarios.
        
        Args:
            scenarios: List of scenario dictionaries
            
        Returns:
            List of simulation results
        """
        results = []
        
        for scenario in scenarios:
            result = self.simulate_scenario(**scenario)
            results.append(result)
        
        return results
    
    def generate_scenario_grid(
        self,
        base_scenario: Dict[str, float],
        param_ranges: Dict[str, List[float]],
        n_points: int = 10
    ) -> List[Dict[str, float]]:
        """
        Generate a grid of scenarios for parameter exploration.
        
        Args:
            base_scenario: Base scenario parameters
            param_ranges: Parameter ranges to explore
            n_points: Number of points per parameter
            
        Returns:
            List of scenario dictionaries
        """
        scenarios = []
        
        # Generate parameter combinations
        param_names = list(param_ranges.keys())
        param_values = list(param_ranges.values())
        
        # Create meshgrid
        mesh = np.meshgrid(*[np.linspace(min_vals, max_vals, n_points) 
                           for min_vals, max_vals in param_values])
        
        # Flatten and create scenarios
        for i in range(mesh[0].size):
            scenario = base_scenario.copy()
            for j, param_name in enumerate(param_names):
                scenario[param_name] = mesh[j].flat[i]
            scenarios.append(scenario)
        
        return scenarios
    
    def compare_scenarios(
        self,
        scenarios: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Compare multiple simulation scenarios.
        
        Args:
            scenarios: List of simulation results
            
        Returns:
            DataFrame with comparison metrics
        """
        comparison_data = []
        
        for i, scenario in enumerate(scenarios):
            row = {
                'scenario_id': i,
                'rainfall_mm': scenario['scenario']['rainfall_mm'],
                'temperature_C': scenario['scenario']['temperature_C'],
                'fertilizer_kg': scenario['scenario']['fertilizer_kg'],
                'pesticide_ml': scenario['scenario']['pesticide_ml'],
                'predicted_yield': scenario['predictions']['yield_kg_per_acre'],
                'environmental_impact': scenario['predictions']['environmental_impact_score'],
                'water_efficiency': scenario['efficiency_metrics']['water_efficiency_kg_per_mm'],
                'fertilizer_efficiency': scenario['efficiency_metrics']['fertilizer_efficiency_kg_per_kg'],
                'cost_benefit_ratio': scenario['efficiency_metrics']['cost_benefit_ratio']
            }
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def find_optimal_scenario(
        self,
        scenarios: List[Dict[str, Any]],
        objective: str = 'yield',
        constraints: Optional[Dict[str, Tuple[float, float]]] = None
    ) -> Dict[str, Any]:
        """
        Find the optimal scenario based on specified objective.
        
        Args:
            scenarios: List of simulation results
            objective: Optimization objective ('yield', 'environmental', 'efficiency')
            constraints: Optional constraints on parameters
            
        Returns:
            Optimal scenario
        """
        if not scenarios:
            raise ValueError("No scenarios provided")
        
        # Apply constraints if specified
        filtered_scenarios = scenarios
        if constraints:
            filtered_scenarios = []
            for scenario in scenarios:
                valid = True
                for param, (min_val, max_val) in constraints.items():
                    if param in scenario['scenario']:
                        value = scenario['scenario'][param]
                        if value < min_val or value > max_val:
                            valid = False
                            break
                if valid:
                    filtered_scenarios.append(scenario)
        
        if not filtered_scenarios:
            raise ValueError("No scenarios meet the specified constraints")
        
        # Find optimal scenario based on objective
        if objective == 'yield':
            optimal = max(filtered_scenarios, 
                         key=lambda x: x['predictions']['yield_kg_per_acre'])
        elif objective == 'environmental':
            optimal = min(filtered_scenarios, 
                         key=lambda x: x['predictions']['environmental_impact_score'])
        elif objective == 'efficiency':
            optimal = max(filtered_scenarios, 
                         key=lambda x: x['efficiency_metrics']['cost_benefit_ratio'])
        else:
            raise ValueError(f"Unknown objective: {objective}")
        
        return optimal


class ScenarioGenerator:
    """Generate realistic agricultural scenarios for simulation."""
    
    def __init__(self):
        self.parameter_ranges = {
            'rainfall_mm': (400, 1200),
            'temperature_C': (15, 35),
            'fertilizer_kg': (0, 500),
            'pesticide_ml': (0, 200)
        }
    
    def generate_random_scenarios(
        self,
        n_scenarios: int = 100,
        base_scenario: Optional[Dict[str, float]] = None
    ) -> List[Dict[str, float]]:
        """
        Generate random agricultural scenarios.
        
        Args:
            n_scenarios: Number of scenarios to generate
            base_scenario: Base scenario to modify
            
        Returns:
            List of scenario dictionaries
        """
        if base_scenario is None:
            base_scenario = {
                'soil_type': 'loam',
                'crop_type': 'wheat'
            }
        
        scenarios = []
        
        for _ in range(n_scenarios):
            scenario = base_scenario.copy()
            
            # Generate random parameters within ranges
            for param, (min_val, max_val) in self.parameter_ranges.items():
                scenario[param] = np.random.uniform(min_val, max_val)
            
            scenarios.append(scenario)
        
        return scenarios
    
    def generate_parameter_sweep(
        self,
        base_scenario: Dict[str, float],
        parameter: str,
        min_val: float,
        max_val: float,
        n_points: int = 20
    ) -> List[Dict[str, float]]:
        """
        Generate scenarios by sweeping a single parameter.
        
        Args:
            base_scenario: Base scenario parameters
            parameter: Parameter to sweep
            min_val: Minimum value
            max_val: Maximum value
            n_points: Number of points
            
        Returns:
            List of scenario dictionaries
        """
        scenarios = []
        values = np.linspace(min_val, max_val, n_points)
        
        for value in values:
            scenario = base_scenario.copy()
            scenario[parameter] = value
            scenarios.append(scenario)
        
        return scenarios 