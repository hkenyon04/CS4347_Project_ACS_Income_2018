# Binary Income Classification on ACS 2018 Data

A comprehensive machine learning project that predicts whether individuals earn above $50,000 annually using demographic and employment data from the 2018 American Community Survey (ACS).

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Project Overview

This project implements and compares machine learning models for binary income classification using the ACS 2018 Public Use Microdata Sample (PUMS). The dataset contains 1.66 million instances across all 50 U.S. states and Puerto Rico, providing rich demographic and employment features for income prediction.

### Key Features
- **Large-scale dataset**: 1.66M instances with comprehensive demographic coverage
- **Multiple models**: Logistic Regression baseline and optimized LightGBM
- **Interpretability**: SHAP values for feature importance and prediction explanations
- **Fairness analysis**: Performance evaluation across sex, race, and geographic groups
- **Threshold optimization**: F1 score maximization for imbalanced data

## Results

| Model | AUC | Precision | Recall | F1 Score |
|-------|-----|-----------|--------|----------|
| Logistic Regression (Baseline) | 0.8XX | 0.XX | 0.XX | 0.XX |
| LightGBM (Optimized) | 0.8XX | 0.XX | 0.XX | 0.XX |

- Exceeds 0.80 AUC threshold requirement
- Minimal performance disparity across demographic groups
- Consistent generalization across all 51 geographic regions
- Interpretable predictions via SHAP analysis

## Dataset

**Source**: [OpenML - ACS Income 2018 (Dataset ID: 43136)](https://www.openml.org/d/43136)

**Features** (11 original):
- **Demographics**: Age (AGEP), Sex (SEX), Race (RAC1P), Marital Status (MAR), Place of Birth (POBP)
- **Employment**: Occupation (OCCP), Class of Worker (COW), Hours Worked per Week (WKHP)
- **Education**: Educational Attainment (SCHL)
- **Other**: Relationship Status (RELP), State (ST)

**Target**: Person's Total Income (PINCP) → Binary classification at $50,000 threshold

**Key Characteristics**:
- 1,664,500 instances
- Zero missing values
- All features are numeric
- Class imbalance: ~75% ≤$50k, ~25% >$50k

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/hunterkenyon/acs-income-classification.git
cd [destination_folder]
```
2. **Extract desired files**
- Simply use the files you want, just load the .ipynb file in whatever you already have set up.

## Methodology

### 1. Data Preprocessing
- **Split**: 80% train / 20% test with stratified sampling by state
- **Cross-validation**: 5-fold stratified CV for hyperparameter tuning
- **Feature scaling**: StandardScaler for continuous features (age, work hours)
- **Encoding**: Target encoding for high-cardinality features (529 occupations, 224 birthplaces)

### 2. Feature Engineering
Created interaction terms based on pairplot analysis:
- Age × Education
- Work Hours × Education
- Age² (quadratic)

### 3. Models

**Baseline: Logistic Regression**
- L2 regularization (Ridge)
- Balanced class weights
- Interpretable coefficients

**Improved: LightGBM**
- Gradient boosting decision trees
- L1/L2 regularization
- Feature/bagging fractions (0.8)
- Early stopping
- Optimized hyperparameters via grid search

### 4. Evaluation
- **Metrics**: AUC-ROC (primary), Precision, Recall, F1 Score
- **Interpretability**: SHAP values for feature importance and prediction explanations
- **Fairness**: Performance analysis across sex, race, and geography
- **Optimization**: Threshold tuning for F1 maximization

## Key Findings

### Feature Importance (SHAP)
1. **Education (SCHL)**: Strongest predictor
2. **Occupation (OCCP)**: Second highest importance
3. **Work Hours (WKHP)**: Third highest importance
4. **Age × Education**: Meaningful interaction effect
5. **Age (AGEP)**: Moderate importance with quadratic relationship

### Fairness Analysis
- **Sex disparity**: <0.05 AUC difference 
- **Race variation**: <0.10 AUC range 
- **Geographic consistency**: Performance stable across all states 

### Model Insights
- Non-linear models (LightGBM) outperform linear baseline
- Feature interactions significantly improve predictions
- Education amplifies the value of age and work hours
- Model generalizes well across diverse geographic regions

## Technologies Used

- **Python 3.8+**: Core programming language
- **Pandas & NumPy**: Data manipulation and numerical operations
- **Scikit-learn**: Machine learning models and preprocessing
- **LightGBM**: Gradient boosting framework
- **SHAP**: Model interpretability and explainability
- **Matplotlib & Seaborn**: Data visualization
- **Category Encoders**: Target encoding for categorical features
- **Jupyter Notebook**: Interactive development environment

## References

1. Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). "Retiring Adult: New Datasets for Fair Machine Learning." *Advances in Neural Information Processing Systems, 34*, 6478-6490.

2. Ke, G., Meng, Q., Finley, T., et al. (2017). "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *Advances in Neural Information Processing Systems, 30*.

3. Lundberg, S. M., & Lee, S. I. (2017). "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems, 30*.

4. United States Census Bureau (2018). "American Community Survey Public Use Microdata Sample (PUMS)."

## Author

**Hunter Kenyon**
- GitHub: hkenyon04
- Email: oxs9@txstate.edu

## Acknowledgments

- U.S. Census Bureau for providing the ACS PUMS dataset
- OpenML platform for dataset hosting and accessibility
- Anthropic's Claude for project assistance and guidance
- Course instructors for valuable feedback and direction

## Contact

For questions, suggestions, or collaboration opportunities:
- Open an issue on GitHub
- Email: oxs9@txstate.edu

---

## Future Work

- [ ] Multi-class income bracket classification
- [ ] Temporal validation on 2019-2023 ACS data
- [ ] Ensemble methods (LightGBM + XGBoost)
- [ ] Causal inference analysis for education impact
- [ ] Web API deployment for real-time predictions
- [ ] Fairness intervention techniques
- [ ] Extended feature set (industry, union status, etc.)
