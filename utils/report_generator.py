"""
PDF Report Generator for Agricultural Simulation Results.
"""

import os
import tempfile
from datetime import datetime
from typing import Dict, List, Any, Optional
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import io
import base64


class AgriculturalReportGenerator:
    """Generate PDF reports for agricultural simulation results."""
    
    def __init__(self, page_size='A4'):
        self.page_size = A4 if page_size == 'A4' else letter
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom paragraph styles for the report."""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            alignment=TA_CENTER,
            textColor=colors.darkgreen
        ))
        
        # Section header style
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            spaceAfter=12,
            spaceBefore=20,
            textColor=colors.darkblue
        ))
        
        # Subsection header style
        self.styles.add(ParagraphStyle(
            name='SubsectionHeader',
            parent=self.styles['Heading3'],
            fontSize=14,
            spaceAfter=8,
            spaceBefore=12,
            textColor=colors.darkred
        ))
        
        # Normal text style
        self.styles.add(ParagraphStyle(
            name='NormalText',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=6,
            leading=14
        ))
        
        # Highlighted text style
        self.styles.add(ParagraphStyle(
            name='HighlightedText',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=6,
            leading=14,
            textColor=colors.darkgreen,
            fontName='Helvetica-Bold'
        ))
    
    def generate_simulation_report(
        self,
        simulation_result: Dict[str, Any],
        explanation_result: Optional[Dict[str, Any]] = None,
        optimization_insights: Optional[Dict[str, Any]] = None,
        include_charts: bool = True
    ) -> bytes:
        """
        Generate a comprehensive PDF report for simulation results.
        
        Args:
            simulation_result: Results from agricultural simulation
            explanation_result: Optional SHAP/LIME explanation results
            optimization_insights: Optional optimization analysis
            include_charts: Whether to include visualizations
            
        Returns:
            PDF file as bytes
        """
        # Create temporary file for PDF
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_file:
            pdf_path = tmp_file.name
        
        # Create PDF document
        doc = SimpleDocTemplate(pdf_path, pagesize=self.page_size)
        story = []
        
        # Add title page
        story.extend(self._create_title_page(simulation_result))
        
        # Add executive summary
        story.extend(self._create_executive_summary(simulation_result))
        
        # Add input parameters section
        story.extend(self._create_input_parameters_section(simulation_result))
        
        # Add simulation outputs section
        story.extend(self._create_simulation_outputs_section(simulation_result))
        
        # Add cost-benefit analysis
        story.extend(self._create_cost_benefit_analysis(simulation_result))
        
        # Add explanation section if available
        if explanation_result:
            story.extend(self._create_explanation_section(explanation_result))
        
        # Add optimization insights if available
        if optimization_insights:
            story.extend(self._create_optimization_insights_section(optimization_insights))
        
        # Add recommendations section
        story.extend(self._create_recommendations_section(simulation_result))
        
        # Add charts if requested
        if include_charts:
            story.extend(self._create_charts_section(simulation_result))
        
        # Add appendix
        story.extend(self._create_appendix(simulation_result))
        
        # Build PDF
        doc.build(story)
        
        # Read PDF and return as bytes
        with open(pdf_path, 'rb') as f:
            pdf_bytes = f.read()
        
        # Clean up temporary file
        os.unlink(pdf_path)
        
        return pdf_bytes
    
    def _create_title_page(self, simulation_result: Dict[str, Any]) -> List:
        """Create the title page."""
        elements = []
        
        # Title
        title = Paragraph("Agricultural Simulation Report", self.styles['CustomTitle'])
        elements.append(title)
        elements.append(Spacer(1, 30))
        
        # Subtitle
        subtitle = Paragraph(
            f"Yield Prediction & Optimization Analysis<br/>"
            f"Crop: {simulation_result['scenario']['crop_type'].title()}<br/>"
            f"Soil Type: {simulation_result['scenario']['soil_type'].title()}",
            self.styles['SectionHeader']
        )
        elements.append(subtitle)
        elements.append(Spacer(1, 40))
        
        # Report details
        report_details = [
            ['Report Generated:', datetime.now().strftime('%B %d, %Y at %I:%M %p')],
            ['Simulation Date:', datetime.now().strftime('%B %d, %Y')],
            ['Report Type:', 'Agricultural Yield Simulation'],
            ['Model Version:', 'GenAI Agricultural Simulator v1.0']
        ]
        
        details_table = Table(report_details, colWidths=[2*inch, 3*inch])
        details_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        
        elements.append(details_table)
        elements.append(Spacer(1, 40))
        
        # Key metrics summary
        key_metrics = [
            ['Predicted Yield:', f"{simulation_result['predictions']['yield_kg_per_acre']:.1f} kg/acre"],
            ['Environmental Impact:', f"{simulation_result['predictions']['environmental_impact_score']:.2f}"],
            ['Cost-Benefit Ratio:', f"{simulation_result['efficiency_metrics']['cost_benefit_ratio']:.2f}"]
        ]
        
        metrics_table = Table(key_metrics, colWidths=[2*inch, 3*inch])
        metrics_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        
        elements.append(metrics_table)
        elements.append(Spacer(1, 30))
        
        return elements
    
    def _create_executive_summary(self, simulation_result: Dict[str, Any]) -> List:
        """Create executive summary section."""
        elements = []
        
        # Section header
        elements.append(Paragraph("Executive Summary", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        # Summary text
        yield_pred = simulation_result['predictions']['yield_kg_per_acre']
        env_impact = simulation_result['predictions']['environmental_impact_score']
        cost_benefit = simulation_result['efficiency_metrics']['cost_benefit_ratio']
        
        summary_text = f"""
        This report presents the results of an agricultural simulation analysis for 
        {simulation_result['scenario']['crop_type']} cultivation on {simulation_result['scenario']['soil_type']} soil. 
        The simulation predicts a yield of <b>{yield_pred:.1f} kg/acre</b> with an environmental impact score of 
        <b>{env_impact:.2f}</b> and a cost-benefit ratio of <b>{cost_benefit:.2f}</b>.
        
        The analysis considers key agricultural inputs including rainfall, temperature, 
        fertilizer application, and pesticide usage. The simulation provides insights into 
        optimal resource allocation strategies for maximizing yield while minimizing 
        environmental impact and costs.
        """
        
        elements.append(Paragraph(summary_text, self.styles['NormalText']))
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _create_input_parameters_section(self, simulation_result: Dict[str, Any]) -> List:
        """Create input parameters section."""
        elements = []
        
        elements.append(Paragraph("Input Parameters", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        # Input parameters table
        scenario = simulation_result['scenario']
        
        input_data = [
            ['Parameter', 'Value', 'Unit', 'Description'],
            ['Crop Type', scenario['crop_type'].title(), '-', 'Type of crop being cultivated'],
            ['Soil Type', scenario['soil_type'].title(), '-', 'Soil classification'],
            ['Rainfall', f"{scenario['rainfall_mm']:.1f}", 'mm', 'Total rainfall during growing season'],
            ['Temperature', f"{scenario['temperature_C']:.1f}", '°C', 'Average temperature during growing season'],
            ['Fertilizer', f"{scenario['fertilizer_kg']:.1f}", 'kg/acre', 'Fertilizer application rate'],
            ['Pesticide', f"{scenario['pesticide_ml']:.1f}", 'ml/acre', 'Pesticide application rate']
        ]
        
        input_table = Table(input_data, colWidths=[1.5*inch, 1*inch, 0.8*inch, 2.7*inch])
        input_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        
        elements.append(input_table)
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _create_simulation_outputs_section(self, simulation_result: Dict[str, Any]) -> List:
        """Create simulation outputs section."""
        elements = []
        
        elements.append(Paragraph("Simulation Outputs", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        # Predictions
        elements.append(Paragraph("Predictions", self.styles['SubsectionHeader']))
        
        predictions = simulation_result['predictions']
        predictions_data = [
            ['Output', 'Value', 'Unit', 'Description'],
            ['Predicted Yield', f"{predictions['yield_kg_per_acre']:.1f}", 'kg/acre', 'Expected crop yield per acre'],
            ['Environmental Impact', f"{predictions['environmental_impact_score']:.2f}", 'score', 'Environmental impact assessment (lower is better)']
        ]
        
        predictions_table = Table(predictions_data, colWidths=[2*inch, 1.2*inch, 0.8*inch, 2*inch])
        predictions_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        
        elements.append(predictions_table)
        elements.append(Spacer(1, 15))
        
        # Efficiency metrics
        elements.append(Paragraph("Efficiency Metrics", self.styles['SubsectionHeader']))
        
        efficiency = simulation_result['efficiency_metrics']
        efficiency_data = [
            ['Metric', 'Value', 'Unit', 'Description'],
            ['Water Efficiency', f"{efficiency['water_efficiency_kg_per_mm']:.2f}", 'kg/mm', 'Yield per unit of rainfall'],
            ['Fertilizer Efficiency', f"{efficiency['fertilizer_efficiency_kg_per_kg']:.2f}", 'kg/kg', 'Yield per unit of fertilizer'],
            ['Cost-Benefit Ratio', f"{efficiency['cost_benefit_ratio']:.2f}", 'ratio', 'Revenue to cost ratio']
        ]
        
        efficiency_table = Table(efficiency_data, colWidths=[2*inch, 1.2*inch, 0.8*inch, 2*inch])
        efficiency_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        
        elements.append(efficiency_table)
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _create_cost_benefit_analysis(self, simulation_result: Dict[str, Any]) -> List:
        """Create cost-benefit analysis section."""
        elements = []
        
        elements.append(Paragraph("Cost-Benefit Analysis", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        # Calculate costs and revenue
        scenario = simulation_result['scenario']
        predictions = simulation_result['predictions']
        
        fertilizer_cost = scenario['fertilizer_kg'] * 50  # Rs 50 per kg
        pesticide_cost = scenario['pesticide_ml'] * 0.5   # Rs 0.5 per ml
        total_cost = fertilizer_cost + pesticide_cost
        revenue = predictions['yield_kg_per_acre'] * 25   # Rs 25 per kg
        net_profit = revenue - total_cost
        
        # Cost breakdown
        elements.append(Paragraph("Cost Breakdown", self.styles['SubsectionHeader']))
        
        cost_data = [
            ['Item', 'Quantity', 'Unit Cost (₹)', 'Total Cost (₹)'],
            ['Fertilizer', f"{scenario['fertilizer_kg']:.1f} kg", '50.00', f"{fertilizer_cost:.2f}"],
            ['Pesticide', f"{scenario['pesticide_ml']:.1f} ml", '0.50', f"{pesticide_cost:.2f}"],
            ['', '', 'Total Cost:', f"{total_cost:.2f}"],
        ]
        
        cost_table = Table(cost_data, colWidths=[1.5*inch, 1*inch, 1.2*inch, 1.3*inch])
        cost_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('ALIGN', (2, 0), (3, -1), 'RIGHT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTNAME', (2, -1), (3, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        
        elements.append(cost_table)
        elements.append(Spacer(1, 15))
        
        # Revenue and profit analysis
        elements.append(Paragraph("Revenue & Profit Analysis", self.styles['SubsectionHeader']))
        
        revenue_data = [
            ['Item', 'Value', 'Unit', 'Amount (₹)'],
            ['Yield', f"{predictions['yield_kg_per_acre']:.1f}", 'kg/acre', ''],
            ['Market Price', '25.00', '₹/kg', ''],
            ['Total Revenue', '', '', f"{revenue:.2f}"],
            ['Total Cost', '', '', f"{total_cost:.2f}"],
            ['Net Profit', '', '', f"{net_profit:.2f}"],
            ['Profit Margin', f"{(net_profit/revenue)*100:.1f}%", '', ''],
        ]
        
        revenue_table = Table(revenue_data, colWidths=[1.5*inch, 1*inch, 0.8*inch, 1.7*inch])
        revenue_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('ALIGN', (3, 0), (3, -1), 'RIGHT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTNAME', (0, -2), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('BACKGROUND', (0, -2), (-1, -1), colors.lightgreen),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        
        elements.append(revenue_table)
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _create_explanation_section(self, explanation_result: Dict[str, Any]) -> List:
        """Create explanation section for SHAP/LIME results."""
        elements = []
        
        elements.append(Paragraph("AI Model Explanations", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        elements.append(Paragraph("Feature Importance Analysis", self.styles['SubsectionHeader']))
        
        # Feature importance table
        if 'feature_importance' in explanation_result:
            importance_data = [['Feature', 'Importance Score', 'Impact']]
            
            for feature, importance in explanation_result['feature_importance'].items():
                impact = "High" if importance > 0.5 else "Medium" if importance > 0.25 else "Low"
                importance_data.append([feature, f"{importance:.3f}", impact])
            
            importance_table = Table(importance_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
            importance_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ]))
            
            elements.append(importance_table)
            elements.append(Spacer(1, 15))
        
        # Explanation summary
        explanation_text = """
        The feature importance analysis shows which input parameters have the greatest 
        impact on yield predictions. This information helps in understanding the key 
        drivers of agricultural productivity and can guide resource allocation decisions.
        """
        
        elements.append(Paragraph(explanation_text, self.styles['NormalText']))
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _create_optimization_insights_section(self, optimization_insights: Dict[str, Any]) -> List:
        """Create optimization insights section."""
        elements = []
        
        elements.append(Paragraph("Optimization Insights", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        # Key differentiators
        if 'key_differentiators' in optimization_insights:
            elements.append(Paragraph("Key Differentiators", self.styles['SubsectionHeader']))
            
            diff_data = [['Feature', 'Optimal Value', 'Z-Score', 'Significance']]
            
            for diff in optimization_insights['key_differentiators']['distinctive_features'][:5]:
                diff_data.append([
                    diff['feature'],
                    f"{diff['optimal_value']:.1f}",
                    f"{diff['z_score']:.2f}",
                    diff['significance']
                ])
            
            diff_table = Table(diff_data, colWidths=[1.5*inch, 1.2*inch, 1*inch, 1.3*inch])
            diff_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ]))
            
            elements.append(diff_table)
            elements.append(Spacer(1, 15))
        
        # Optimization summary
        if 'yield_improvement' in optimization_insights:
            improvement_text = f"""
            The optimization analysis shows a potential yield improvement of 
            <b>{optimization_insights['yield_improvement']:.1f} kg/acre</b> compared to average scenarios. 
            This improvement is achieved through optimal resource allocation and 
            consideration of key differentiating factors.
            """
            
            elements.append(Paragraph(improvement_text, self.styles['NormalText']))
            elements.append(Spacer(1, 20))
        
        return elements
    
    def _create_recommendations_section(self, simulation_result: Dict[str, Any]) -> List:
        """Create recommendations section."""
        elements = []
        
        elements.append(Paragraph("Recommendations", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        # Generate recommendations based on results
        yield_pred = simulation_result['predictions']['yield_kg_per_acre']
        env_impact = simulation_result['predictions']['environmental_impact_score']
        cost_benefit = simulation_result['efficiency_metrics']['cost_benefit_ratio']
        
        recommendations = []
        
        # Yield-based recommendations
        if yield_pred > 2500:
            recommendations.append("Excellent yield prediction. Consider maintaining current practices.")
        elif yield_pred > 2000:
            recommendations.append("Good yield prediction. Minor optimizations may improve results.")
        else:
            recommendations.append("Yield below optimal levels. Review input parameters and consider adjustments.")
        
        # Environmental impact recommendations
        if env_impact < 20:
            recommendations.append("Low environmental impact. Current practices are environmentally sustainable.")
        elif env_impact < 50:
            recommendations.append("Moderate environmental impact. Consider reducing chemical inputs.")
        else:
            recommendations.append("High environmental impact. Implement sustainable farming practices.")
        
        # Cost-benefit recommendations
        if cost_benefit > 3.0:
            recommendations.append("Excellent cost-benefit ratio. Current strategy is economically viable.")
        elif cost_benefit > 2.0:
            recommendations.append("Good cost-benefit ratio. Consider optimizing input costs.")
        else:
            recommendations.append("Low cost-benefit ratio. Review pricing strategy and input efficiency.")
        
        # Create recommendations table
        rec_data = [['Category', 'Assessment', 'Recommendation']]
        
        # Yield recommendation
        yield_assessment = "Excellent" if yield_pred > 2500 else "Good" if yield_pred > 2000 else "Needs Improvement"
        rec_data.append(['Yield', yield_assessment, recommendations[0]])
        
        # Environmental recommendation
        env_assessment = "Excellent" if env_impact < 20 else "Good" if env_impact < 50 else "Needs Improvement"
        rec_data.append(['Environmental Impact', env_assessment, recommendations[1]])
        
        # Cost-benefit recommendation
        cb_assessment = "Excellent" if cost_benefit > 3.0 else "Good" if cost_benefit > 2.0 else "Needs Improvement"
        rec_data.append(['Cost-Benefit', cb_assessment, recommendations[2]])
        
        rec_table = Table(rec_data, colWidths=[1.5*inch, 1.5*inch, 3*inch])
        rec_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        
        elements.append(rec_table)
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _create_charts_section(self, simulation_result: Dict[str, Any]) -> List:
        """Create charts section with visualizations."""
        elements = []
        
        elements.append(Paragraph("Visualizations", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        # Create sample charts (in a real implementation, you would pass actual chart data)
        try:
            # Create a simple bar chart of input parameters
            fig, ax = plt.subplots(figsize=(8, 6))
            
            scenario = simulation_result['scenario']
            params = ['Rainfall\n(mm)', 'Temperature\n(°C)', 'Fertilizer\n(kg)', 'Pesticide\n(ml)']
            values = [scenario['rainfall_mm'], scenario['temperature_C'], 
                     scenario['fertilizer_kg'], scenario['pesticide_ml']]
            
            bars = ax.bar(params, values, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
            ax.set_title('Input Parameters Overview', fontweight='bold')
            ax.set_ylabel('Value')
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + max(values)*0.01,
                       f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()
            
            # Save chart to bytes
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
            img_buffer.seek(0)
            
            # Add chart to PDF
            elements.append(Image(img_buffer, width=6*inch, height=4.5*inch))
            elements.append(Spacer(1, 15))
            
            plt.close()
            
        except Exception as e:
            # If chart creation fails, add a note
            elements.append(Paragraph(
                f"Note: Chart generation encountered an error: {str(e)}", 
                self.styles['NormalText']
            ))
        
        return elements
    
    def _create_appendix(self, simulation_result: Dict[str, Any]) -> List:
        """Create appendix section."""
        elements = []
        
        elements.append(Paragraph("Appendix", self.styles['SectionHeader']))
        elements.append(Spacer(1, 12))
        
        # Model information
        elements.append(Paragraph("Model Information", self.styles['SubsectionHeader']))
        
        model_info = [
            ['Parameter', 'Value'],
            ['Model Type', 'XGBoost Regression'],
            ['Features', '4 (rainfall, temperature, fertilizer, pesticide)'],
            ['Training Data', 'Synthetic agricultural dataset'],
            ['Validation Method', 'Train-Test Split (80-20)'],
            ['Performance Metric', 'R² Score and RMSE']
        ]
        
        model_table = Table(model_info, colWidths=[2.5*inch, 3.5*inch])
        model_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        
        elements.append(model_table)
        elements.append(Spacer(1, 20))
        
        # Assumptions
        elements.append(Paragraph("Assumptions", self.styles['SubsectionHeader']))
        
        assumptions_text = """
        • Market price of crop: ₹25 per kg<br/>
        • Fertilizer cost: ₹50 per kg<br/>
        • Pesticide cost: ₹0.5 per ml<br/>
        • Environmental impact calculation includes nitrate leaching, chemical pollution, and water stress<br/>
        • All other farming costs (labor, equipment, etc.) are assumed to be constant<br/>
        • Weather conditions remain stable throughout the growing season<br/>
        • No major pest outbreaks or disease incidents
        """
        
        elements.append(Paragraph(assumptions_text, self.styles['NormalText']))
        elements.append(Spacer(1, 20))
        
        return elements


def generate_simulation_report_pdf(
    simulation_result: Dict[str, Any],
    explanation_result: Optional[Dict[str, Any]] = None,
    optimization_insights: Optional[Dict[str, Any]] = None,
    include_charts: bool = True
) -> bytes:
    """
    Convenience function to generate a PDF report for simulation results.
    
    Args:
        simulation_result: Results from agricultural simulation
        explanation_result: Optional SHAP/LIME explanation results
        optimization_insights: Optional optimization analysis
        include_charts: Whether to include visualizations
        
    Returns:
        PDF file as bytes
    """
    generator = AgriculturalReportGenerator()
    return generator.generate_simulation_report(
        simulation_result, explanation_result, optimization_insights, include_charts
    ) 