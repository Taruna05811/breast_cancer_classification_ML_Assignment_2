# Breast Cancer Classification Using Multiple ML Models

## 📋 Table of Contents
- [Problem Statement](#problem-statement)
- [Dataset Description](#dataset-description)
- [Machine Learning Models](#machine-learning-models)
- [Evaluation Metrics](#evaluation-metrics)
- [Model Performance Comparison](#model-performance-comparison)
- [Streamlit Web Application](#streamlit-web-application)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [Deployment](#deployment)

---

## 🎯 Problem Statement

The objective of this project is to build and compare multiple machine learning classification models to predict whether a breast tumor is **malignant** or **benign** based on diagnostic features.

### Project Workflow
This project demonstrates an end-to-end ML workflow including:

- ✅ Data preprocessing
- ✅ Model implementation (6 different algorithms)
- ✅ Model evaluation and comparison
- ✅ Web app deployment using Streamlit

---

## 📊 Dataset Description

The dataset used in this project is the **Breast Cancer Wisconsin (Diagnostic) Dataset** obtained from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)).

### Dataset Characteristics

| Property | Value |
|----------|-------|
| **Total Instances** | 569 |
| **Total Features** | 30 numerical features |
| **Target Variable** | `diagnosis` (0 = Malignant, 1 = Benign) |
| **Classification Type** | Binary Classification |

### Assignment Requirements ✔

- ✅ Minimum 12 features (30 features available)
- ✅ Minimum 500 instances (569 instances available)

The dataset is downloaded from the official UCI repository and cached locally for efficient reuse.

---

## 🤖 Machine Learning Models

The following **six classification models** were implemented and trained on the same dataset:

1. **Logistic Regression** - Linear probabilistic classifier
2. **Decision Tree Classifier** - Tree-based rule learning
3. **K-Nearest Neighbors (KNN)** - Instance-based learning
4. **Gaussian Naive Bayes** - Probabilistic classifier
5. **Random Forest** - Ensemble model (bagging)
6. **XGBoost** - Ensemble model (boosting)

All models were evaluated using the same train-test split for fair comparison.

---

## 📈 Evaluation Metrics

Each model was evaluated using the following metrics:

- **Accuracy** - Overall correctness
- **AUC Score** - Area Under the ROC Curve
- **Precision** - Positive predictive value
- **Recall** - Sensitivity/True positive rate
- **F1 Score** - Harmonic mean of precision and recall
- **MCC** - Matthews Correlation Coefficient

---

## 🏆 Model Performance Comparison

### Performance Table

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|----------|----------|-----|-----------|--------|----------|-----|
| **Logistic Regression** | 0.9737 | 0.9974 | 0.9722 | 0.9859 | 0.9790 | 0.9439 |
| **Decision Tree** | 0.9386 | 0.9369 | 0.9571 | 0.9437 | 0.9504 | 0.8701 |
| **KNN** | 0.9474 | 0.9820 | 0.9577 | 0.9577 | 0.9577 | 0.8880 |
| **Naive Bayes** | 0.9737 | 0.9984 | 0.9595 | 1.0000 | 0.9793 | 0.9447 |
| **Random Forest** | 0.9649 | 0.9980 | 0.9589 | 0.9859 | 0.9722 | 0.9253 |
| **XGBoost** | 0.9561 | 0.9908 | 0.9583 | 0.9718 | 0.9650 | 0.9064 |

### Key Observations

| Model | Observation |
|-------|-------------|
| **Logistic Regression** | Performs extremely well due to near-linear separability of the dataset. Strong generalization with high AUC and MCC. |
| **Decision Tree** | Slightly lower performance compared to other models, possibly due to overfitting on training data. |
| **KNN** | Good performance but sensitive to feature scaling and local data structure. |
| **Naive Bayes** | Achieves highest AUC and perfect recall (1.0), indicating strong probabilistic separation. |
| **Random Forest** | Provides stable and strong performance due to ensemble averaging of multiple decision trees. |
| **XGBoost** | Competitive performance with balanced precision and recall, benefiting from gradient boosting framework. |

### 💡 Insights

- **Best Overall Performance**: Logistic Regression and Naive Bayes (97.37% accuracy)
- **Perfect Recall**: Naive Bayes achieves 100% recall, missing no malignant cases
- **Most Stable**: Random Forest provides consistent performance across all metrics
- Ensemble models and probabilistic models perform strongly, indicating that the features provide excellent discriminatory power

---

## 🌐 Streamlit Web Application

### Features

The deployed Streamlit app includes:

- 📤 **Dataset Upload** - Upload custom test datasets in CSV format
- 🎛️ **Model Selection** - Choose from 6 trained models via dropdown
- 📊 **Metrics Display** - View all evaluation metrics in real-time
- 🔢 **Confusion Matrix** - Visual representation of predictions
- 🎯 **Precomputed Results** - Default test results for demonstration

Users can upload custom test datasets or use the internal test dataset for evaluation.

---

## 📁 Project Structure

```
breast_cancer_classification/
│
├── app.py                          # Streamlit web application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── test/
│   ├── sample_test_upload.csv     # Sample test data
│   └── generate_test_csv.py       # Test data generator script
│
└── models/
    ├── data_loader.py             # Dataset loading utilities
    ├── train_all_models.py        # Model training script
    └── trained_models/
        ├── logistic_model.pkl
        ├── decision_tree_model.pkl
        ├── knn_model.pkl
        ├── naive_bayes_model.pkl
        ├── random_forest_model.pkl
        ├── xgboost_model.pkl
        ├── scaler.pkl             # Feature scaler
        └── default_metrics.json   # Precomputed metrics
```

---

## 🚀 Installation & Usage

### Prerequisites

- Python 3.8+
- pip package manager

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd breast_cancer_classification
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train models (optional)**
   ```bash
   python models/train_all_models.py
   ```

4. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

5. **Access the app**
   - Open your browser and navigate to `http://localhost:8501`

---

## 🌍 Deployment

The application is deployed using **Streamlit Community Cloud**.

### Deployment Steps

1. ✅ Push repository to GitHub
2. ✅ Connect GitHub repository in [Streamlit Cloud](https://streamlit.io/cloud)
3. ✅ Deploy `app.py`
4. ✅ Access live web application

### Live Demo

🔗 [Access the deployed application](https://your-app-url.streamlit.app)

---

## 📝 License

This project is created for educational purposes.

## 👤 Author

Created as part of M.Tech Machine Learning coursework.

---

## 🙏 Acknowledgments

- Dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
- Framework: [Streamlit](https://streamlit.io/)
- ML Libraries: scikit-learn, XGBoost