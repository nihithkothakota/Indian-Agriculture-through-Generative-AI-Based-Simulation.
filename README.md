# 🌾 GenAI Agricultural Decision Support System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **AI-Powered Agricultural Simulation & Optimization Platform for Indian Farming**

A comprehensive Generative AI-powered platform that simulates agricultural scenarios, optimizes resource allocation, and provides data-driven recommendations for farmers, researchers, and policymakers in Indian agriculture.

## 📋 Table of Contents

- [🎯 Project Overview](#-project-overview)
- [✨ Key Features](#-key-features)
- [🖼️ Screenshots](#️-screenshots)
- [🚀 Quick Start](#-quick-start)
- [📦 Installation](#-installation)
- [💻 Usage](#-usage)
- [🏗️ Architecture](#️-architecture)
- [📁 Project Structure](#-project-structure)
- [🔧 Configuration](#-configuration)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [🙏 Acknowledgments](#-acknowledgments)

## 🎯 Project Overview

The GenAI Agricultural Decision Support System is designed to revolutionize agricultural decision-making in India through:

- **🔬 Synthetic Data Generation**: VAE/GAN models create realistic agricultural datasets
- **⚗️ Scenario Simulation**: "What-if" analysis for different resource combinations
- **🧠 AI Optimization**: Machine learning algorithms optimize resource allocation
- **📊 Explainable AI**: SHAP/LIME explanations for transparent decision-making
- **📄 Professional Reports**: Automated PDF report generation
- **🌍 Region-Specific Modeling**: Location-aware recommendations

### 🎯 Target Users

- **🌾 Smallholder Farmers**: Site-specific recommendations for limited resources
- **🏭 Commercial Farms**: Large-scale optimization and cost analysis
- **🔬 Agricultural Researchers**: Simulation tools for hypothesis testing
- **📊 Policy Makers**: Regional insights for programs and subsidies
- **🏢 AgriTech Companies**: Integration into precision farming platforms

## ✨ Key Features

### 🔬 **Synthetic Data Generation**
- **VAE/GAN Models**: Generate realistic agricultural datasets
- **Mixed Data Types**: Handle categorical and numerical variables
- **Quality Assessment**: Statistical validation of synthetic data
- **Scalable Generation**: Create datasets of any size

### ⚗️ **Agricultural Simulation Engine**
- **Yield Prediction**: ML models predict crop yields
- **Environmental Impact**: Assess sustainability metrics
- **Resource Optimization**: Optimize water, fertilizer, pesticide usage
- **Scenario Comparison**: Compare multiple farming strategies

### 🧠 **Explainable AI Integration**
- **SHAP Analysis**: Global and local feature importance
- **LIME Explanations**: Model-agnostic local explanations
- **Feature Impact**: Understand key drivers of yield
- **Optimization Insights**: Explain why certain strategies are optimal

### 📊 **Interactive Dashboard**
- **Real-time Simulation**: Instant scenario analysis
- **Visual Analytics**: Interactive charts and graphs
- **Data Exploration**: Comprehensive data analysis tools
- **Multi-page Interface**: Organized workflow navigation

### 📄 **Professional Report Generation**
- **PDF Reports**: Comprehensive analysis documents
- **Executive Summaries**: Stakeholder-friendly summaries
- **Cost-Benefit Analysis**: Detailed financial breakdowns
- **Customizable Content**: Choose sections and visualizations

### 🌍 **Region-Specific Modeling**
- **Location Awareness**: Tailored to local conditions
- **Climate Integration**: Weather and soil considerations
- **Crop-Specific**: Optimized for different crop types
- **Cultural Adaptation**: Respects local farming practices

## 🖼️ Screenshots

### 📊 Main Dashboard
![Dashboard Overview](docs/images/dashboard-overview.png)
*Main simulation interface with real-time analysis*

### 🔬 Data Generation
![Data Generation](docs/images/data-generation.png)
*Synthetic data generation with quality metrics*

### ⚗️ Simulation Engine
![Simulation](docs/images/simulation.png)
*Agricultural scenario simulation and optimization*

### 🧠 Explainable AI
![SHAP Analysis](docs/images/shap-analysis.png)
*SHAP feature importance analysis*

### 📄 PDF Reports
![PDF Report](docs/images/pdf-report.png)
*Professional PDF report generation*

*Note: Screenshots are placeholders. Replace with actual application screenshots.*

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- 8GB+ RAM (recommended for large datasets)
- Modern web browser

### Quick Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/genai-agricultural-system.git
cd genai-agricultural-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run dashboard/main.py
```

## 📦 Installation

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/genai-agricultural-system.git
cd genai-agricultural-system
```

### Step 2: Set Up Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
# Install all required packages
pip install -r requirements.txt

# Or install core dependencies only
pip install torch streamlit pandas numpy scikit-learn xgboost shap
```

### Step 4: Verify Installation
```bash
# Test the installation
python -c "import torch, streamlit, shap; print('Installation successful!')"
```

## 💻 Usage

### 1. **Launch the Application**
```bash
streamlit run dashboard/main.py
```

The application will open in your default web browser at `http://localhost:8501`

### 2. **Data Generation**
1. Navigate to "🔬 Data Generation" page
2. Choose data source (Sample, Upload, or VAE Generated)
3. Configure parameters and generate data
4. View data statistics and visualizations

### 3. **Run Simulations**
1. Go to "⚗️ Simulation" page
2. Train the simulation models
3. Set input parameters (rainfall, temperature, fertilizer, pesticide)
4. Run single or multiple scenario simulations
5. Analyze results and generate PDF reports

### 4. **AI Explanations**
1. Visit "🧠 Optimization" page
2. Generate multiple scenarios
3. View SHAP and LIME explanations
4. Understand feature importance and optimization insights

### 5. **Generate Reports**
1. Navigate to "📄 Reports" page
2. Configure report options
3. Generate comprehensive PDF reports
4. Download and share with stakeholders

### Example Workflow
```python
# Generate sample data
from utils.data_utils import AgriculturalDataProcessor
processor = AgriculturalDataProcessor()
data = processor.generate_sample_data(1000)

# Run simulation
from simulation.agricultural_simulator import AgriculturalSimulator
simulator = AgriculturalSimulator()
simulator.train_models(data)

# Generate report
from utils.report_generator import generate_simulation_report_pdf
pdf_bytes = generate_simulation_report_pdf(simulation_result)
```

## 🏗️ Architecture

### System Components
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Layer    │    │  AI/ML Layer    │    │  UI Layer       │
├─────────────────┤    ├─────────────────┤    ├─────────────────┤
│ • Raw Data      │    │ • VAE/GAN       │    │ • Streamlit     │
│ • Synthetic     │    │ • XGBoost       │    │ • Plotly        │
│ • Processed     │    │ • SHAP/LIME     │    │ • Matplotlib    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                    ┌─────────────────┐
                    │  Business Logic │
                    ├─────────────────┤
                    │ • Simulation    │
                    │ • Optimization  │
                    │ • Reporting     │
                    └─────────────────┘
```

### Technology Stack
- **Backend**: Python 3.8+, PyTorch, XGBoost, Scikit-learn
- **Frontend**: Streamlit, Plotly, Matplotlib
- **AI/ML**: VAE, GAN, SHAP, LIME
- **Data**: Pandas, NumPy, GeoPandas
- **Reports**: ReportLab, Matplotlib
- **Deployment**: Docker (optional)

## 📁 Project Structure

```
genai-agricultural-system/
├── 📁 data/                          # Data storage
│   ├── raw/                         # Original datasets
│   ├── processed/                   # Cleaned data
│   └── synthetic/                   # Generated data
│
├── 📁 models/                       # AI/ML models
│   ├── vae/                        # Variational Autoencoders
│   │   └── agricultural_vae.py
│   ├── gan/                        # Generative Adversarial Networks
│   └── optimization/               # Optimization models
│
├── 📁 simulation/                   # Simulation engine
│   ├── agricultural_simulator.py   # Main simulator
│   └── explainable_simulator.py    # AI explanations
│
├── 📁 dashboard/                    # Web interface
│   ├── main.py                     # Main Streamlit app
│   └── explainable_dashboard.py    # AI explanations UI
│
├── 📁 utils/                        # Utilities
│   ├── data_utils.py               # Data processing
│   └── report_generator.py         # PDF generation
│
├── 📁 notebooks/                    # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_synthetic_data_evaluation.ipynb
│   └── 03_explainable_ai_analysis.ipynb
│
├── 📁 tests/                        # Unit tests
├── 📁 docs/                         # Documentation
├── 📁 api/                          # REST API (future)
├── 📁 region/                       # Region-specific data
├── 📁 optimization/                 # Optimization algorithms
│
├── 📄 requirements.txt              # Python dependencies
├── 📄 README.md                     # This file
├── 📄 LICENSE                       # MIT License
└── 📄 .gitignore                    # Git ignore rules
```

## 🔧 Configuration

### Environment Variables
Create a `.env` file in the root directory:
```bash
# Database configuration
DATABASE_URL=sqlite:///agricultural_data.db

# Model parameters
MODEL_TYPE=xgboost
LATENT_DIM=32
HIDDEN_DIM=128

# Report settings
REPORT_TEMPLATE=comprehensive
PAGE_SIZE=A4

# API settings (future)
API_HOST=localhost
API_PORT=8000
```

### Model Configuration
```python
# VAE Configuration
vae_config = {
    'latent_dim': 32,
    'hidden_dim': 128,
    'learning_rate': 1e-3,
    'batch_size': 64,
    'epochs': 100
}

# Simulation Configuration
sim_config = {
    'model_type': 'xgboost',
    'n_estimators': 100,
    'max_depth': 6,
    'random_state': 42
}
```

## 🤝 Contributing

We welcome contributions! Please follow these steps:

### 1. Fork the Repository
```bash
git clone https://github.com/yourusername/genai-agricultural-system.git
cd genai-agricultural-system
```

### 2. Create Feature Branch
```bash
git checkout -b feature/amazing-feature
```

### 3. Make Changes
- Follow PEP 8 style guidelines
- Add tests for new features
- Update documentation

### 4. Commit Changes
```bash
git add .
git commit -m "Add amazing feature"
git push origin feature/amazing-feature
```

### 5. Create Pull Request
- Describe your changes clearly
- Include tests and documentation
- Reference any related issues

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black .
flake8 .

# Run linting
isort .
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2024 GenAI Agricultural System

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 🙏 Acknowledgments

### Research & Data Sources
- **Indian Agricultural Research Institute (IARI)**: Agricultural datasets and domain expertise
- **ICAR (Indian Council of Agricultural Research)**: Research collaboration and validation
- **Government of India**: Agricultural statistics and policy data

### Open Source Community
- **PyTorch Team**: Deep learning framework
- **Streamlit Team**: Web application framework
- **SHAP/LIME Authors**: Explainable AI methodologies
- **ReportLab Team**: PDF generation library

### Academic Support
- **Agricultural Universities**: Domain expertise and validation
- **Research Institutions**: Methodology review and testing
- **Farming Communities**: Real-world feedback and insights

### Technology Partners
- **Cloud Providers**: AWS, GCP, Azure for deployment
- **Data Providers**: Weather APIs, soil databases
- **AgriTech Companies**: Integration and deployment support

---

## 📞 Support & Contact

- **Documentation**: [Wiki](https://github.com/yourusername/genai-agricultural-system/wiki)
- **Issues**: [GitHub Issues](https://github.com/yourusername/genai-agricultural-system/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/genai-agricultural-system/discussions)
- **Email**: support@genai-agricultural.com

## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yourusername/genai-agricultural-system&type=Date)](https://star-history.com/#yourusername/genai-agricultural-system&Date)

---

**Made with ❤️ for Indian Agriculture**

*Empowering farmers with AI-driven insights for sustainable and profitable farming.* 