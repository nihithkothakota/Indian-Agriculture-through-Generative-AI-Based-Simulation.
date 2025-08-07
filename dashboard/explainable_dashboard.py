"""
Enhanced Streamlit dashboard with SHAP and LIME explanations for agricultural simulation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_utils import AgriculturalDataProcessor
from simulation.explainable_simulator import ExplainableAgriculturalSimulator, ExplainableScenarioAnalyzer
from simulation.agricultural_simulator import ScenarioGenerator

# Page configuration
st.set_page_config(
    page_title="Explainable Agricultural Simulation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .explanation-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #007bff;
        margin: 1rem 0;
    }
    .feature-importance {
        background-color: #e8f5e8;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard function."""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Explainable Agricultural Simulation</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Overview", "🔬 Data & Training", "📊 SHAP Analysis", "🍋 LIME Explanations", "🎯 Optimization Insights"]
    )
    
    if page == "🏠 Overview":
        show_overview()
    elif page == "🔬 Data & Training":
        show_data_training()
    elif page == "📊 SHAP Analysis":
        show_shap_analysis()
    elif page == "🍋 LIME Explanations":
        show_lime_explanations()
    elif page == "🎯 Optimization Insights":
        show_optimization_insights()

def show_overview():
    """Show overview page."""
    st.header("Explainable AI for Agricultural Simulation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Why Explainable AI?")
        st.markdown("""
        - **Transparency**: Understand how AI makes decisions
        - **Trust**: Build confidence in AI recommendations
        - **Debugging**: Identify and fix model biases
        - **Compliance**: Meet regulatory requirements
        - **User Adoption**: Help farmers understand recommendations
        """)
    
    with col2:
        st.subheader("🔍 Explanation Methods")
        st.markdown("""
        - **SHAP (SHapley Additive exPlanations)**: 
          - Global and local feature importance
          - Fair attribution of predictions
        - **LIME (Local Interpretable Model-agnostic Explanations)**:
          - Local explanations for individual predictions
          - Model-agnostic approach
        """)
    
    # Key benefits
    st.subheader("💡 Key Benefits for Agriculture")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🌾 For Farmers:**
        - Understand why certain inputs are recommended
        - See the impact of each factor on yield
        - Make informed decisions about resource allocation
        """)
    
    with col2:
        st.markdown("""
        **🔬 For Researchers:**
        - Validate model behavior
        - Identify important features
        - Debug model predictions
        """)
    
    with col3:
        st.markdown("""
        **📊 For Policy Makers:**
        - Transparent decision-making process
        - Evidence-based recommendations
        - Accountability in AI systems
        """)

def show_data_training():
    """Show data and training page."""
    st.header("🔬 Data & Model Training")
    
    # Generate or load data
    if 'explainable_simulator' not in st.session_state:
        with st.spinner("Initializing explainable simulator..."):
            # Generate training data
            processor = AgriculturalDataProcessor()
            training_data = processor.generate_sample_data(2000)
            
            # Train explainable simulator
            explainable_simulator = ExplainableAgriculturalSimulator(model_type='xgboost')
            training_metrics = explainable_simulator.train_models(training_data)
            
            st.session_state['explainable_simulator'] = explainable_simulator
            st.session_state['training_data'] = training_data
            st.session_state['training_metrics'] = training_metrics
            
            st.success("Explainable simulator trained successfully!")
    
    simulator = st.session_state['explainable_simulator']
    training_data = st.session_state['training_data']
    metrics = st.session_state['training_metrics']
    
    # Display training metrics
    st.subheader("📈 Training Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Yield R²", f"{metrics['yield_r2']:.3f}")
    
    with col2:
        st.metric("Yield RMSE", f"{metrics['yield_rmse']:.1f}")
    
    with col3:
        st.metric("Environmental R²", f"{metrics['environmental_r2']:.3f}")
    
    with col4:
        st.metric("Environmental RMSE", f"{metrics['environmental_rmse']:.1f}")
    
    # Global feature importance
    st.subheader("🌍 Global Feature Importance")
    
    global_importance = simulator.get_global_feature_importance()
    
    # Create bar chart
    fig = px.bar(global_importance, x='feature', y='importance',
                 title="Global Feature Importance for Yield Prediction",
                 color='importance', color_continuous_scale='viridis')
    fig.update_layout(xaxis_title="Features", yaxis_title="Importance Score")
    st.plotly_chart(fig, use_container_width=True)
    
    # Display importance table
    st.dataframe(global_importance, use_container_width=True)

def show_shap_analysis():
    """Show SHAP analysis page."""
    st.header("📊 SHAP Analysis")
    
    if 'explainable_simulator' not in st.session_state:
        st.warning("Please train the model first in the Data & Training page.")
        return
    
    simulator = st.session_state['explainable_simulator']
    training_data = st.session_state['training_data']
    
    # Sample data for SHAP analysis
    sample_size = st.sidebar.slider("Sample size for SHAP analysis:", 50, 200, 100)
    sample_data = training_data.sample(n=sample_size, random_state=42)
    X_sample = sample_data[['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml']].values
    
    # Calculate SHAP values
    with st.spinner("Calculating SHAP values..."):
        shap_values = simulator.explainer.shap_values(X_sample)
    
    # SHAP Summary Plot
    st.subheader("📊 SHAP Summary Plot")
    st.markdown("""
    This plot shows the distribution of SHAP values for each feature. 
    Red indicates higher feature values, blue indicates lower values.
    """)
    
    # Create SHAP summary plot using matplotlib
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, 
                      feature_names=['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml'],
                      show=False)
    plt.title('SHAP Summary Plot - Feature Impact on Yield Prediction', fontsize=16, fontweight='bold')
    st.pyplot(fig)
    
    # Individual prediction explanation
    st.subheader("🎯 Individual Prediction Explanation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        rainfall = st.slider("Rainfall (mm):", 200.0, 1500.0, 800.0)
        temperature = st.slider("Temperature (°C):", 10.0, 40.0, 25.0)
    
    with col2:
        fertilizer = st.slider("Fertilizer (kg):", 0.0, 500.0, 150.0)
        pesticide = st.slider("Pesticide (ml):", 0.0, 200.0, 50.0)
    
    if st.button("Generate SHAP Explanation"):
        features = np.array([[rainfall, temperature, fertilizer, pesticide]])
        
        # Get prediction and explanation
        result, explanation = simulator.simulate_scenario_with_explanation(
            rainfall_mm=rainfall,
            temperature_C=temperature,
            fertilizer_kg=fertilizer,
            pesticide_ml=pesticide
        )
        
        # Display results
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Predicted Yield", f"{result['predictions']['yield_kg_per_acre']:.1f} kg/acre")
        
        with col2:
            st.metric("Environmental Impact", f"{result['predictions']['environmental_impact_score']:.2f}")
        
        with col3:
            st.metric("Cost-Benefit Ratio", f"{result['efficiency_metrics']['cost_benefit_ratio']:.2f}")
        
        # SHAP force plot
        st.subheader("SHAP Force Plot")
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.force_plot(simulator.explainer.expected_value, 
                        explanation.shap_values[0], 
                        features[0],
                        feature_names=['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml'],
                        show=False)
        plt.title('SHAP Force Plot - Individual Prediction Explanation', fontweight='bold')
        st.pyplot(fig)
        
        # Feature importance for this prediction
        st.subheader("Feature Importance for This Prediction")
        
        importance_df = pd.DataFrame({
            'Feature': list(explanation.feature_importance.keys()),
            'Importance': list(explanation.feature_importance.values())
        }).sort_values('Importance', ascending=False)
        
        fig = px.bar(importance_df, x='Feature', y='Importance',
                     title="Local Feature Importance",
                     color='Importance', color_continuous_scale='viridis')
        st.plotly_chart(fig, use_container_width=True)

def show_lime_explanations():
    """Show LIME explanations page."""
    st.header("🍋 LIME Explanations")
    
    if 'explainable_simulator' not in st.session_state:
        st.warning("Please train the model first in the Data & Training page.")
        return
    
    simulator = st.session_state['explainable_simulator']
    
    st.markdown("""
    LIME (Local Interpretable Model-agnostic Explanations) provides local explanations 
    for individual predictions by approximating the model around the prediction point.
    """)
    
    # Scenario input
    st.subheader("🎯 Generate LIME Explanation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        rainfall = st.slider("Rainfall (mm):", 200.0, 1500.0, 800.0, key="lime_rainfall")
        temperature = st.slider("Temperature (°C):", 10.0, 40.0, 25.0, key="lime_temp")
    
    with col2:
        fertilizer = st.slider("Fertilizer (kg):", 0.0, 500.0, 150.0, key="lime_fertilizer")
        pesticide = st.slider("Pesticide (ml):", 0.0, 200.0, 50.0, key="lime_pesticide")
    
    if st.button("Generate LIME Explanation", key="lime_button"):
        features = np.array([rainfall, temperature, fertilizer, pesticide])
        
        # Generate LIME explanation
        lime_explanation = simulator.lime_explainer.explain_instance(
            features, 
            simulator.yield_model.predict,
            num_features=4
        )
        
        # Display prediction
        st.subheader("📊 Prediction Results")
        
        # Get full simulation result
        result, _ = simulator.simulate_scenario_with_explanation(
            rainfall_mm=rainfall,
            temperature_C=temperature,
            fertilizer_kg=fertilizer,
            pesticide_ml=pesticide
        )
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Predicted Yield", f"{result['predictions']['yield_kg_per_acre']:.1f} kg/acre")
        
        with col2:
            st.metric("Environmental Impact", f"{result['predictions']['environmental_impact_score']:.2f}")
        
        with col3:
            st.metric("Cost-Benefit Ratio", f"{result['efficiency_metrics']['cost_benefit_ratio']:.2f}")
        
        # LIME explanation plot
        st.subheader("🍋 LIME Explanation")
        
        # Create LIME plot
        fig, ax = plt.subplots(figsize=(10, 6))
        lime_explanation.as_pyplot_figure()
        plt.title('LIME Explanation - Feature Contributions', fontweight='bold')
        st.pyplot(fig)
        
        # Display explanation details
        st.subheader("📝 Explanation Details")
        
        explanation_list = lime_explanation.as_list()
        
        for feature, weight in explanation_list:
            if weight > 0:
                impact = "Positive"
                color = "green"
            else:
                impact = "Negative"
                color = "red"
            
            st.markdown(f"""
            <div class="feature-importance">
                <strong>{feature}</strong>: {weight:.3f} ({impact} impact)
            </div>
            """, unsafe_allow_html=True)
        
        # Comparison with SHAP
        st.subheader("🔄 SHAP vs LIME Comparison")
        
        # Get SHAP explanation for comparison
        _, explanation = simulator.simulate_scenario_with_explanation(
            rainfall_mm=rainfall,
            temperature_C=temperature,
            fertilizer_kg=fertilizer,
            pesticide_ml=pesticide
        )
        
        comparison_data = []
        for feature, lime_weight in explanation_list:
            shap_weight = explanation.feature_importance.get(feature, 0)
            comparison_data.append({
                'Feature': feature,
                'LIME': lime_weight,
                'SHAP': shap_weight,
                'Difference': abs(lime_weight - shap_weight)
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Create comparison chart
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='LIME',
            x=comparison_df['Feature'],
            y=comparison_df['LIME'],
            marker_color='lightblue'
        ))
        
        fig.add_trace(go.Bar(
            name='SHAP',
            x=comparison_df['Feature'],
            y=comparison_df['SHAP'],
            marker_color='lightcoral'
        ))
        
        fig.update_layout(
            title="LIME vs SHAP Feature Importance Comparison",
            barmode='group',
            xaxis_title="Features",
            yaxis_title="Importance Score"
        )
        
        st.plotly_chart(fig, use_container_width=True)

def show_optimization_insights():
    """Show optimization insights page."""
    st.header("🎯 Optimization Insights")
    
    if 'explainable_simulator' not in st.session_state:
        st.warning("Please train the model first in the Data & Training page.")
        return
    
    simulator = st.session_state['explainable_simulator']
    
    # Generate scenarios for optimization analysis
    st.subheader("🔬 Scenario Generation")
    
    n_scenarios = st.slider("Number of scenarios to generate:", 10, 100, 50)
    
    if st.button("Generate and Analyze Scenarios"):
        with st.spinner("Generating scenarios and analyzing..."):
            # Generate scenarios
            scenario_generator = ScenarioGenerator()
            scenarios = scenario_generator.generate_random_scenarios(n_scenarios)
            
            # Simulate scenarios with explanations
            scenario_results = []
            explanations = []
            
            for scenario in scenarios:
                result, explanation = simulator.simulate_scenario_with_explanation(**scenario)
                scenario_results.append(result)
                explanations.append(explanation)
            
            st.session_state['scenario_results'] = scenario_results
            st.session_state['explanations'] = explanations
            
            st.success(f"Generated and analyzed {n_scenarios} scenarios!")
    
    if 'scenario_results' in st.session_state:
        scenario_results = st.session_state['scenario_results']
        explanations = st.session_state['explanations']
        
        # Find optimal scenario
        optimal_scenario = max(scenario_results, key=lambda x: x['predictions']['yield_kg_per_acre'])
        
        st.subheader("🏆 Optimal Scenario Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Optimal Yield", f"{optimal_scenario['predictions']['yield_kg_per_acre']:.1f} kg/acre")
        
        with col2:
            st.metric("Environmental Impact", f"{optimal_scenario['predictions']['environmental_impact_score']:.2f}")
        
        with col3:
            st.metric("Cost-Benefit Ratio", f"{optimal_scenario['efficiency_metrics']['cost_benefit_ratio']:.2f}")
        
        # Optimal scenario parameters
        st.subheader("📋 Optimal Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Input Parameters:**")
            st.write(f"- Rainfall: {optimal_scenario['scenario']['rainfall_mm']:.1f} mm")
            st.write(f"- Temperature: {optimal_scenario['scenario']['temperature_C']:.1f} °C")
        
        with col2:
            st.write("**Resource Allocation:**")
            st.write(f"- Fertilizer: {optimal_scenario['scenario']['fertilizer_kg']:.1f} kg")
            st.write(f"- Pesticide: {optimal_scenario['scenario']['pesticide_ml']:.1f} ml")
        
        # Optimization explanation
        st.subheader("🧠 Why This Scenario is Optimal")
        
        optimization_explanation = simulator.explain_optimization_decision(
            scenario_results, optimal_scenario
        )
        
        # Key differentiators
        st.markdown("**Key Differentiators:**")
        for diff in optimization_explanation['key_differentiators']['distinctive_features'][:3]:
            st.markdown(f"""
            <div class="explanation-box">
                <strong>{diff['feature']}</strong>: {diff['optimal_value']:.1f} 
                (z-score: {diff['z_score']:.2f}, Significance: {diff['significance']})
            </div>
            """, unsafe_allow_html=True)
        
        # Feature importance analysis across scenarios
        st.subheader("📊 Feature Importance Patterns")
        
        # Analyze importance patterns
        analyzer = ExplainableScenarioAnalyzer(simulator)
        analysis_results = analyzer.analyze_scenario_comparison(scenario_results)
        
        importance_patterns = analysis_results['importance_patterns']
        
        # Create importance variability chart
        importance_data = []
        for feature in ['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml']:
            importance_data.append({
                'Feature': feature,
                'Mean Importance': importance_patterns['mean_importance'][feature],
                'Std Importance': importance_patterns['std_importance'][feature]
            })
        
        importance_df = pd.DataFrame(importance_data)
        
        fig = px.bar(importance_df, x='Feature', y='Mean Importance',
                     error_y='Std Importance',
                     title="Feature Importance Across Scenarios",
                     color='Mean Importance', color_continuous_scale='viridis')
        st.plotly_chart(fig, use_container_width=True)
        
        # Similar but different scenarios
        st.subheader("🔍 Similar Scenarios, Different Outcomes")
        
        similar_but_different = analysis_results['similar_but_different']
        
        if similar_but_different:
            st.write(f"Found {len(similar_but_different)} pairs of similar scenarios with different outcomes:")
            
            for i, pair in enumerate(similar_but_different[:3]):  # Show first 3
                with st.expander(f"Pair {i+1}: Yield difference = {pair['yield_difference']:.1f} kg/acre"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Scenario 1:**")
                        st.write(f"- Yield: {pair['scenario1']['predictions']['yield_kg_per_acre']:.1f} kg/acre")
                        st.write(f"- Rainfall: {pair['scenario1']['scenario']['rainfall_mm']:.1f} mm")
                        st.write(f"- Fertilizer: {pair['scenario1']['scenario']['fertilizer_kg']:.1f} kg")
                    
                    with col2:
                        st.write("**Scenario 2:**")
                        st.write(f"- Yield: {pair['scenario2']['predictions']['yield_kg_per_acre']:.1f} kg/acre")
                        st.write(f"- Rainfall: {pair['scenario2']['scenario']['rainfall_mm']:.1f} mm")
                        st.write(f"- Fertilizer: {pair['scenario2']['scenario']['fertilizer_kg']:.1f} kg")
                    
                    st.write("**Key Differences:**")
                    for diff in pair['key_differences'][:2]:
                        st.write(f"- {diff['feature']}: {diff['difference']:.1f} ({diff['percentage_diff']:.1f}%)")
        else:
            st.info("No similar scenarios with significantly different outcomes found.")

if __name__ == "__main__":
    main() 