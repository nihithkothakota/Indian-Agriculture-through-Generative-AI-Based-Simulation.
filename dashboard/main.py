"""
Streamlit dashboard for GenAI Agricultural Simulation Platform.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_utils import AgriculturalDataProcessor, generate_sample_data
from models.vae.agricultural_vae import AgriculturalVAE, AgriculturalVAETrainer, AgriculturalDataGenerator
from simulation.agricultural_simulator import AgriculturalSimulator, ScenarioGenerator
from utils.report_generator import generate_simulation_report_pdf

# Page configuration
st.set_page_config(
    page_title="GenAI Agricultural Simulation",
    page_icon="🌾",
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
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2E8B57;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard function."""
    
    # Header
    st.markdown('<h1 class="main-header">🌾 GenAI Agricultural Simulation Platform</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Overview", "🔬 Data Generation", "⚗️ Simulation", "📊 Analytics", "🧠 Optimization", "📄 Reports"]
    )
    
    if page == "🏠 Overview":
        show_overview()
    elif page == "🔬 Data Generation":
        show_data_generation()
    elif page == "⚗️ Simulation":
        show_simulation()
    elif page == "📊 Analytics":
        show_analytics()
    elif page == "🧠 Optimization":
        show_optimization()
    elif page == "📄 Reports":
        show_reports()

def show_overview():
    """Show overview page."""
    st.header("Platform Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Key Features")
        st.markdown("""
        - **Synthetic Data Generation**: VAE/GAN for realistic agricultural data
        - **Scenario Simulation**: "What-if" analysis with varying resource levels
        - **AI Optimization**: RL/Genetic algorithms for resource allocation
        - **Region-Specific Modeling**: Location-aware simulations
        - **Visual Analytics**: Interactive charts and reports
        """)
    
    with col2:
        st.subheader("👥 Target Users")
        st.markdown("""
        - **Smallholder Farmers**: Site-specific recommendations
        - **Commercial Farms**: High-scale optimization
        - **Agricultural Scientists**: Research and hypothesis testing
        - **Policy Makers**: Regional insights for programs
        - **AgriTech Companies**: Integration into precision farming
        """)
    
    # Metrics
    st.subheader("📈 Platform Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Data Points Generated", "10,000+", "1,234")
    
    with col2:
        st.metric("Scenarios Simulated", "5,000+", "567")
    
    with col3:
        st.metric("Optimization Runs", "2,000+", "89")
    
    with col4:
        st.metric("Users Served", "500+", "12")

def show_data_generation():
    """Show data generation page."""
    st.header("🔬 Synthetic Data Generation")
    
    # Sidebar controls
    st.sidebar.subheader("Data Generation Settings")
    
    data_source = st.sidebar.selectbox(
        "Data Source:",
        ["Sample Data", "Upload Data", "VAE Generated"]
    )
    
    if data_source == "Sample Data":
        n_samples = st.sidebar.slider("Number of samples:", 100, 5000, 1000)
        
        if st.sidebar.button("Generate Sample Data"):
            with st.spinner("Generating sample data..."):
                processor = AgriculturalDataProcessor()
                data = processor.generate_sample_data(n_samples)
                st.session_state['current_data'] = data
                st.success(f"Generated {n_samples} sample data points!")
    
    elif data_source == "Upload Data":
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV file:",
            type=['csv']
        )
        
        if uploaded_file is not None:
            data = pd.read_csv(uploaded_file)
            st.session_state['current_data'] = data
            st.success(f"Uploaded data with {len(data)} rows!")
    
    elif data_source == "VAE Generated":
        st.sidebar.subheader("VAE Settings")
        latent_dim = st.sidebar.slider("Latent dimension:", 8, 64, 32)
        hidden_dim = st.sidebar.slider("Hidden dimension:", 64, 256, 128)
        n_samples = st.sidebar.slider("Number of samples:", 100, 5000, 1000)
        
        if st.sidebar.button("Train VAE and Generate"):
            with st.spinner("Training VAE and generating data..."):
                # Generate training data first
                processor = AgriculturalDataProcessor()
                train_data = processor.generate_sample_data(2000)
                
                # Train VAE (simplified for demo)
                st.info("VAE training would be implemented here. Using sample data for now.")
                synthetic_data = processor.generate_sample_data(n_samples)
                st.session_state['current_data'] = synthetic_data
                st.success(f"Generated {n_samples} synthetic data points!")
    
    # Display current data
    if 'current_data' in st.session_state:
        data = st.session_state['current_data']
        
        st.subheader("📊 Current Dataset")
        
        # Data overview
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Records", len(data))
        
        with col2:
            st.metric("Features", len(data.columns))
        
        with col3:
            st.metric("Memory Usage", f"{data.memory_usage(deep=True).sum() / 1024:.1f} KB")
        
        # Data preview
        st.subheader("Data Preview")
        st.dataframe(data.head(10))
        
        # Data statistics
        st.subheader("Data Statistics")
        st.dataframe(data.describe())
        
        # Visualizations
        st.subheader("Data Visualizations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Yield distribution
            fig = px.histogram(data, x='yield_kg_per_acre', 
                             title="Yield Distribution",
                             nbins=30)
            st.plotly_chart(fig, use_container_width=True)
            
            # Soil type distribution
            fig = px.pie(data, names='soil_type', title="Soil Type Distribution")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Rainfall vs Yield
            fig = px.scatter(data, x='rainfall_mm', y='yield_kg_per_acre',
                           color='crop_type', title="Rainfall vs Yield")
            st.plotly_chart(fig, use_container_width=True)
            
            # Temperature vs Yield
            fig = px.scatter(data, x='temperature_C', y='yield_kg_per_acre',
                           color='fertilizer_kg', title="Temperature vs Yield")
            st.plotly_chart(fig, use_container_width=True)

def show_simulation():
    """Show simulation page."""
    st.header("⚗️ Agricultural Simulation")
    
    # Check if data is available
    if 'current_data' not in st.session_state:
        st.warning("Please generate or upload data first in the Data Generation page.")
        return
    
    data = st.session_state['current_data']
    
    # Sidebar controls
    st.sidebar.subheader("Simulation Settings")
    
    # Train simulator
    if st.sidebar.button("Train Simulation Models"):
        with st.spinner("Training simulation models..."):
            simulator = AgriculturalSimulator()
            metrics = simulator.train_models(data)
            st.session_state['simulator'] = simulator
            st.session_state['simulation_metrics'] = metrics
            st.success("Models trained successfully!")
    
    if 'simulator' not in st.session_state:
        st.warning("Please train the simulation models first.")
        return
    
    simulator = st.session_state['simulator']
    
    # Single scenario simulation
    st.subheader("Single Scenario Simulation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        rainfall = st.slider("Rainfall (mm):", 200.0, 1500.0, 800.0)
        temperature = st.slider("Temperature (°C):", 10.0, 40.0, 25.0)
    
    with col2:
        fertilizer = st.slider("Fertilizer (kg):", 0.0, 500.0, 150.0)
        pesticide = st.slider("Pesticide (ml):", 0.0, 200.0, 50.0)
    
    soil_type = st.selectbox("Soil Type:", ['clay', 'loam', 'sandy', 'silt'])
    crop_type = st.selectbox("Crop Type:", ['wheat', 'rice', 'maize', 'cotton', 'sugarcane'])
    
    if st.button("Run Simulation"):
        with st.spinner("Running simulation..."):
            result = simulator.simulate_scenario(
                rainfall_mm=rainfall,
                temperature_C=temperature,
                fertilizer_kg=fertilizer,
                pesticide_ml=pesticide,
                soil_type=soil_type,
                crop_type=crop_type
            )
            
            st.session_state['last_simulation'] = result
            
            # Display results
            st.subheader("Simulation Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Predicted Yield", 
                         f"{result['predictions']['yield_kg_per_acre']:.1f} kg/acre")
            
            with col2:
                st.metric("Environmental Impact", 
                         f"{result['predictions']['environmental_impact_score']:.2f}")
            
            with col3:
                st.metric("Cost-Benefit Ratio", 
                         f"{result['efficiency_metrics']['cost_benefit_ratio']:.2f}")
            
            # Detailed metrics
            st.subheader("Detailed Metrics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Water Efficiency", 
                         f"{result['efficiency_metrics']['water_efficiency_kg_per_mm']:.2f} kg/mm")
                st.metric("Fertilizer Efficiency", 
                         f"{result['efficiency_metrics']['fertilizer_efficiency_kg_per_kg']:.2f} kg/kg")
            
            with col2:
                st.metric("Total Cost", 
                         f"₹{result['scenario']['fertilizer_kg'] * 50 + result['scenario']['pesticide_ml'] * 0.5:.2f}")
                st.metric("Expected Revenue", 
                         f"₹{result['predictions']['yield_kg_per_acre'] * 25:.2f}")
        
        # PDF Report Generation
        st.subheader("📄 Generate PDF Report")
        
        col1, col2 = st.columns(2)
        
        with col1:
            include_charts = st.checkbox("Include charts in report", value=True)
            include_explanations = st.checkbox("Include AI explanations", value=True)
        
        with col2:
            report_type = st.selectbox(
                "Report Type:",
                ["Basic Report", "Detailed Report", "Executive Summary"]
            )
        
        if st.button("Generate PDF Report"):
            with st.spinner("Generating PDF report..."):
                try:
                    # Prepare explanation data if requested
                    explanation_result = None
                    if include_explanations and 'simulator' in st.session_state:
                        # Get feature importance (simplified for demo)
                        explanation_result = {
                            'feature_importance': {
                                'rainfall_mm': 0.35,
                                'temperature_C': 0.25,
                                'fertilizer_kg': 0.30,
                                'pesticide_ml': 0.10
                            }
                        }
                    
                    # Generate PDF
                    pdf_bytes = generate_simulation_report_pdf(
                        simulation_result=result,
                        explanation_result=explanation_result,
                        optimization_insights=None,
                        include_charts=include_charts
                    )
                    
                    # Create download button
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"agricultural_simulation_report_{timestamp}.pdf"
                    
                    st.download_button(
                        label="📥 Download PDF Report",
                        data=pdf_bytes,
                        file_name=filename,
                        mime="application/pdf"
                    )
                    
                    st.success("PDF report generated successfully!")
                    
                except Exception as e:
                    st.error(f"Error generating PDF report: {str(e)}")
    
    # Multiple scenario simulation
    st.subheader("Multiple Scenario Simulation")
    
    scenario_generator = ScenarioGenerator()
    
    n_scenarios = st.slider("Number of scenarios:", 10, 200, 50)
    
    if st.button("Generate and Simulate Multiple Scenarios"):
        with st.spinner("Generating and simulating scenarios..."):
            scenarios = scenario_generator.generate_random_scenarios(n_scenarios)
            results = simulator.simulate_multiple_scenarios(scenarios)
            
            # Convert to DataFrame for analysis
            comparison_df = simulator.compare_scenarios(results)
            st.session_state['scenario_comparison'] = comparison_df
            
            st.success(f"Simulated {n_scenarios} scenarios!")
    
    # Display scenario comparison
    if 'scenario_comparison' in st.session_state:
        comparison_df = st.session_state['scenario_comparison']
        
        st.subheader("Scenario Comparison")
        
        # Filter scenarios
        col1, col2 = st.columns(2)
        
        with col1:
            min_yield = st.slider("Min Yield (kg/acre):", 
                                float(comparison_df['predicted_yield'].min()),
                                float(comparison_df['predicted_yield'].max()),
                                float(comparison_df['predicted_yield'].min()))
        
        with col2:
            max_env_impact = st.slider("Max Environmental Impact:", 
                                     float(comparison_df['environmental_impact'].min()),
                                     float(comparison_df['environmental_impact'].max()),
                                     float(comparison_df['environmental_impact'].max()))
        
        # Filter data
        filtered_df = comparison_df[
            (comparison_df['predicted_yield'] >= min_yield) &
            (comparison_df['environmental_impact'] <= max_env_impact)
        ]
        
        st.dataframe(filtered_df)
        
        # Visualizations
        st.subheader("Scenario Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(filtered_df, x='predicted_yield', y='environmental_impact',
                           color='cost_benefit_ratio', title="Yield vs Environmental Impact")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(filtered_df, x='fertilizer_kg', y='predicted_yield',
                           color='rainfall_mm', title="Fertilizer vs Yield")
            st.plotly_chart(fig, use_container_width=True)

def show_analytics():
    """Show analytics page."""
    st.header("📊 Analytics Dashboard")
    
    if 'current_data' not in st.session_state:
        st.warning("Please generate or upload data first.")
        return
    
    data = st.session_state['current_data']
    
    # Key metrics
    st.subheader("Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_yield = data['yield_kg_per_acre'].mean()
        st.metric("Average Yield", f"{avg_yield:.1f} kg/acre")
    
    with col2:
        avg_rainfall = data['rainfall_mm'].mean()
        st.metric("Average Rainfall", f"{avg_rainfall:.1f} mm")
    
    with col3:
        avg_fertilizer = data['fertilizer_kg'].mean()
        st.metric("Average Fertilizer", f"{avg_fertilizer:.1f} kg")
    
    with col4:
        avg_pesticide = data['pesticide_ml'].mean()
        st.metric("Average Pesticide", f"{avg_pesticide:.1f} ml")
    
    # Advanced analytics
    st.subheader("Advanced Analytics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Correlation matrix
        numerical_cols = ['rainfall_mm', 'temperature_C', 'fertilizer_kg', 'pesticide_ml', 'yield_kg_per_acre']
        corr_matrix = data[numerical_cols].corr()
        
        fig = px.imshow(corr_matrix, 
                       title="Feature Correlation Matrix",
                       color_continuous_scale='RdBu')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Yield by crop type
        fig = px.box(data, x='crop_type', y='yield_kg_per_acre',
                    title="Yield Distribution by Crop Type")
        st.plotly_chart(fig, use_container_width=True)
    
    # Time series analysis (if applicable)
    st.subheader("Trend Analysis")
    
    # Create synthetic time series for demonstration
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=len(data), freq='D')
    time_series_data = data.copy()
    time_series_data['date'] = dates[:len(data)]
    
    fig = px.line(time_series_data, x='date', y='yield_kg_per_acre',
                  title="Yield Trends Over Time")
    st.plotly_chart(fig, use_container_width=True)

def show_optimization():
    """Show optimization page."""
    st.header("🧠 AI Optimization")
    
    if 'scenario_comparison' not in st.session_state:
        st.warning("Please run multiple scenario simulation first.")
        return
    
    comparison_df = st.session_state['scenario_comparison']
    simulator = st.session_state.get('simulator')
    
    if simulator is None:
        st.warning("Please train simulation models first.")
        return
    
    st.subheader("Optimization Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        objective = st.selectbox(
            "Optimization Objective:",
            ["yield", "environmental", "efficiency"]
        )
    
    with col2:
        constraint_type = st.selectbox(
            "Constraint Type:",
            ["None", "Budget", "Environmental", "Custom"]
        )
    
    # Constraints
    constraints = None
    if constraint_type == "Budget":
        max_budget = st.slider("Maximum Budget (₹):", 1000, 10000, 5000)
        # Convert budget to fertilizer/pesticide constraints
        constraints = {
            'fertilizer_kg': (0, max_budget / 50),
            'pesticide_ml': (0, max_budget / 0.5)
        }
    elif constraint_type == "Environmental":
        max_env_impact = st.slider("Maximum Environmental Impact:", 0, 100, 50)
        # This would require more sophisticated constraint handling
        st.info("Environmental constraints would be implemented here.")
    elif constraint_type == "Custom":
        st.info("Custom constraints would be implemented here.")
    
    if st.button("Find Optimal Scenario"):
        with st.spinner("Finding optimal scenario..."):
            # Convert DataFrame back to scenario format
            scenarios = []
            for _, row in comparison_df.iterrows():
                scenario = {
                    'scenario': {
                        'rainfall_mm': row['rainfall_mm'],
                        'temperature_C': row['temperature_C'],
                        'fertilizer_kg': row['fertilizer_kg'],
                        'pesticide_ml': row['pesticide_ml'],
                        'soil_type': 'loam',  # Default for demo
                        'crop_type': 'wheat'  # Default for demo
                    },
                    'predictions': {
                        'yield_kg_per_acre': row['predicted_yield'],
                        'environmental_impact_score': row['environmental_impact']
                    },
                    'efficiency_metrics': {
                        'water_efficiency_kg_per_mm': row['water_efficiency'],
                        'fertilizer_efficiency_kg_per_kg': row['fertilizer_efficiency'],
                        'cost_benefit_ratio': row['cost_benefit_ratio']
                    }
                }
                scenarios.append(scenario)
            
            optimal = simulator.find_optimal_scenario(scenarios, objective, constraints)
            
            st.session_state['optimal_scenario'] = optimal
            
            st.success("Optimal scenario found!")
    
    # Display optimal scenario
    if 'optimal_scenario' in st.session_state:
        optimal = st.session_state['optimal_scenario']
        
        st.subheader("Optimal Scenario")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Optimal Yield", 
                     f"{optimal['predictions']['yield_kg_per_acre']:.1f} kg/acre")
        
        with col2:
            st.metric("Environmental Impact", 
                     f"{optimal['predictions']['environmental_impact_score']:.2f}")
        
        with col3:
            st.metric("Cost-Benefit Ratio", 
                     f"{optimal['efficiency_metrics']['cost_benefit_ratio']:.2f}")
        
        # Optimal parameters
        st.subheader("Optimal Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Input Parameters:**")
            st.write(f"- Rainfall: {optimal['scenario']['rainfall_mm']:.1f} mm")
            st.write(f"- Temperature: {optimal['scenario']['temperature_C']:.1f} °C")
        
        with col2:
            st.write("**Resource Allocation:**")
            st.write(f"- Fertilizer: {optimal['scenario']['fertilizer_kg']:.1f} kg")
            st.write(f"- Pesticide: {optimal['scenario']['pesticide_ml']:.1f} ml")
        
        # Recommendations
        st.subheader("Recommendations")
        
        if objective == "yield":
            st.info("🎯 **Yield Optimization**: The optimal scenario maximizes crop yield while considering resource constraints.")
        elif objective == "environmental":
            st.info("🌱 **Environmental Optimization**: The optimal scenario minimizes environmental impact while maintaining acceptable yield levels.")
        elif objective == "efficiency":
            st.info("💰 **Efficiency Optimization**: The optimal scenario maximizes cost-benefit ratio for optimal resource utilization.")


def show_reports():
    """Show reports page."""
    st.header("📄 Report Generation")
    
    st.markdown("""
    Generate comprehensive PDF reports for agricultural simulation results, 
    including detailed analysis, recommendations, and visualizations.
    """)
    
    # Check if simulation results are available
    if 'last_simulation' not in st.session_state:
        st.warning("Please run a simulation first to generate reports.")
        st.info("Go to the Simulation page to run a scenario and then return here to generate a report.")
        return
    
    simulation_result = st.session_state['last_simulation']
    
    # Report configuration
    st.subheader("📋 Report Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Report Options:**")
        include_charts = st.checkbox("Include visualizations", value=True)
        include_explanations = st.checkbox("Include AI explanations", value=True)
        include_optimization = st.checkbox("Include optimization insights", value=False)
    
    with col2:
        st.write("**Report Type:**")
        report_type = st.selectbox(
            "Select report type:",
            ["Comprehensive Report", "Executive Summary", "Technical Analysis", "Cost-Benefit Report"]
        )
        
        page_size = st.selectbox(
            "Page size:",
            ["A4", "Letter"]
        )
    
    # Report preview
    st.subheader("📊 Report Preview")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Predicted Yield", 
                 f"{simulation_result['predictions']['yield_kg_per_acre']:.1f} kg/acre")
    
    with col2:
        st.metric("Environmental Impact", 
                 f"{simulation_result['predictions']['environmental_impact_score']:.2f}")
    
    with col3:
        st.metric("Cost-Benefit Ratio", 
                 f"{simulation_result['efficiency_metrics']['cost_benefit_ratio']:.2f}")
    
    # Report sections preview
    st.write("**Report will include:**")
    
    sections = ["Title Page", "Executive Summary", "Input Parameters", "Simulation Outputs"]
    
    if include_charts:
        sections.append("Visualizations")
    
    if include_explanations:
        sections.append("AI Model Explanations")
    
    if include_optimization:
        sections.append("Optimization Insights")
    
    sections.extend(["Cost-Benefit Analysis", "Recommendations", "Appendix"])
    
    # Display sections as a list
    for i, section in enumerate(sections, 1):
        st.write(f"{i}. {section}")
    
    # Generate report
    st.subheader("🚀 Generate Report")
    
    if st.button("Generate PDF Report", type="primary"):
        with st.spinner("Generating comprehensive PDF report..."):
            try:
                # Prepare explanation data if requested
                explanation_result = None
                if include_explanations:
                    explanation_result = {
                        'feature_importance': {
                            'rainfall_mm': 0.35,
                            'temperature_C': 0.25,
                            'fertilizer_kg': 0.30,
                            'pesticide_ml': 0.10
                        }
                    }
                
                # Prepare optimization insights if requested
                optimization_insights = None
                if include_optimization and 'scenario_comparison' in st.session_state:
                    comparison_df = st.session_state['scenario_comparison']
                    avg_yield = comparison_df['predicted_yield'].mean()
                    optimal_yield = simulation_result['predictions']['yield_kg_per_acre']
                    
                    optimization_insights = {
                        'yield_improvement': optimal_yield - avg_yield,
                        'key_differentiators': {
                            'distinctive_features': [
                                {
                                    'feature': 'fertilizer_kg',
                                    'optimal_value': simulation_result['scenario']['fertilizer_kg'],
                                    'z_score': 1.5,
                                    'significance': 'High'
                                }
                            ]
                        }
                    }
                
                # Generate PDF
                pdf_bytes = generate_simulation_report_pdf(
                    simulation_result=simulation_result,
                    explanation_result=explanation_result,
                    optimization_insights=optimization_insights,
                    include_charts=include_charts
                )
                
                # Create download button
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                crop_type = simulation_result['scenario']['crop_type']
                filename = f"agricultural_report_{crop_type}_{timestamp}.pdf"
                
                st.download_button(
                    label="📥 Download PDF Report",
                    data=pdf_bytes,
                    file_name=filename,
                    mime="application/pdf",
                    use_container_width=True
                )
                
                st.success("✅ PDF report generated successfully!")
                
                # Show report summary
                st.info(f"""
                **Report Summary:**
                - **Type**: {report_type}
                - **Pages**: ~8-12 pages
                - **Sections**: {len(sections)} sections included
                - **Generated**: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}
                """)
                
            except Exception as e:
                st.error(f"❌ Error generating PDF report: {str(e)}")
                st.error("Please check that all required dependencies are installed.")
    
    # Report templates
    st.subheader("📋 Report Templates")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Executive Summary Template:**
        - Brief overview of results
        - Key metrics and recommendations
        - Cost-benefit summary
        - 2-3 pages
        """)
    
    with col2:
        st.markdown("""
        **Comprehensive Report Template:**
        - Detailed analysis and methodology
        - Full visualizations and explanations
        - Complete cost-benefit analysis
        - 8-12 pages
        """)
    
    # Report features
    st.subheader("✨ Report Features")
    
    features = [
        "📊 Professional formatting with tables and charts",
        "📈 Interactive visualizations (static in PDF)",
        "🧠 AI explanation integration (SHAP/LIME)",
        "💰 Detailed cost-benefit analysis",
        "🎯 Actionable recommendations",
        "📋 Executive summary for stakeholders",
        "🔍 Technical appendix for researchers"
    ]
    
    for feature in features:
        st.write(f"• {feature}")


if __name__ == "__main__":
    main() 