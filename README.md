# Deep Learning with ANN for Breast Cancer Classification

# Overview
This project evaluates the effectiveness of Artificial Neural Networks (ANNs)
compared to classical machine learning models on a real-world medical dataset.
The focus is on training stability, generalization performance, and evaluation
rigor.

# Dataset
Breast Cancer Wisconsin (Diagnostic) Dataset  
Source: sklearn.datasets  
Samples: 569 | Features: 30

# Methodology
- ANN implemented using TensorFlow/Keras
- Batch normalization and dropout for regularization
- Adam optimizer with early stopping
- Comparison with Logistic Regression and Random Forest baselines

# Evaluation
- Accuracy, Precision, Recall, F1-score
- Confusion Matrix
- Train/Validation convergence analysis

# Reproducibility
```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
