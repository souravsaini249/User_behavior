
# Predicting Mobile App Deletion and Reinstallation Using Machine Learning

## Project Overview

This project uses supervised machine learning to analyse and predict whether a mobile application user has deleted and reinstalled an application. It uses the **Mobile App Usage and Screen Time (2022–2024)** dataset and focuses on usage patterns, device information, app categories and other user-related features.

The notebook follows a data science workflow covering dataset acquisition, data cleaning, exploratory data analysis, feature engineering, model development, evaluation, hyperparameter tuning and model explainability.

## Research Objective

The main objective is to investigate whether machine learning models can identify patterns associated with mobile application deletion and reinstallation behaviour using available user engagement and usage-related data.

## Dataset

- **Dataset:** Mobile App Usage and Screen Time (2022–2024)
- **Source:** Kaggle
- **Dataset Link:** https://www.kaggle.com/datasets/hamnamunir/mobile-app-usage-and-screen-time-2022-2024
- **Target Variable:** `app_deleted_and_reinstalled`
- **Target Classes:** `Yes` and `No`
- **Number of Records:** 10,000

The notebook downloads the dataset through `kagglehub`. The dataset is not included in this repository; it is retrieved when the notebook is executed.

## Methodology

The project follows a quantitative supervised-classification approach and uses the following stages:

1. **Dataset Acquisition and Inspection** – Download the dataset and inspect its structure, data types, missing values, duplicates and target distribution.
2. **Data Cleaning** – Remove duplicate records, exclude selected irrelevant columns and remove records with a missing target value.
3. **Exploratory Data Analysis (EDA)** – Examine target distribution, app categories, operating systems, device brands, screen time, session duration, subscription types and deletion/reinstallation rates.
4. **Feature Engineering** – Create additional usage indicators:
   - `screen_time_per_session`
   - `data_per_session`
   - `opens_per_session`
   - `spend_per_screen_hour`
5. **Preprocessing** – Use median imputation and standard scaling for numerical features, and most-frequent imputation and ordinal encoding for categorical features.
6. **Train-Test Split** – Split the data into training and test sets using an 80:20 ratio with stratification.
7. **Model Development** – Train and compare four supervised classification algorithms.
8. **Cross-Validation and Tuning** – Use stratified 10-fold cross-validation and `GridSearchCV`, with F1-score as the tuning objective.
9. **Model Evaluation** – Assess accuracy, precision, recall, F1-score and ROC-AUC, supported by classification reports, confusion matrices and ROC curves.
10. **Explainability and Feature Association** – Use SHAP to interpret model feature contributions and Phi-K to examine associations across the dataset variables.

## Machine Learning Algorithms

The notebook evaluates the following classifiers:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

The best model is selected using cross-validation F1-score. This is important because accuracy alone can be misleading when the target classes are not evenly distributed.

## Tools and Libraries

The project is implemented in Python and is designed to run in **Google Colab**.

Main libraries used:

- `pandas` and `numpy` – Data manipulation
- `matplotlib` and `seaborn` – Data visualisation
- `scikit-learn` – Preprocessing, model training, cross-validation, tuning and evaluation
- `shap` – Model explainability
- `phik` – Association analysis
- `kagglehub` – Kaggle dataset download

## How to Run the Project

### Option 1: Google Colab (Recommended)

1. Download or clone this repository.
2. Open [Google Colab](https://colab.research.google.com/).
3. Select **File → Upload notebook** and upload `python work.ipynb`.
4. In Colab, select **Runtime → Run all**.
5. Allow the notebook to install the required packages and download the dataset.
6. If Kaggle requests authentication or access approval, complete the prompts and ensure you have access to the dataset.
7. Run the notebook from top to bottom. The analysis, model comparisons, evaluation outputs and plots will appear below their respective cells.

### Option 2: Local Jupyter Environment

A Python environment with Jupyter Notebook or JupyterLab is required. Install the main dependencies using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn shap imbalanced-learn kagglehub phik jupyter
```

Then launch Jupyter and open the notebook:

```bash
jupyter notebook
```

Run the cells in order. Kaggle dataset access and authentication may need to be configured in the local environment.

## Results Summary

The research evaluation reported the following key results:

- The tuned **Random Forest** achieved the highest test accuracy of **62.55%**.
- **Logistic Regression** achieved the highest reported tuned test F1-score (**0.3940**) and recall (**0.4891**).
- SHAP analysis was used to identify features that contributed to the selected model's predictions.

These results show that the models provide some predictive signal, but performance remains limited. The highest accuracy and highest F1-score belong to different models, so they should not be treated as the same result. The project therefore highlights the need for richer behavioural data and further model improvement.

*Note: Results can vary if the dataset version, package versions, random state, preprocessing or notebook code changes.*

## Repository Structure

```text
.
├── README.md
└── python work.ipynb
```

## Limitations

- The predictions are based on the variables available in the selected dataset.
- The models do not directly observe all possible reasons for app deletion, such as dissatisfaction, changing needs, technical faults or privacy concerns.
- The reported predictive performance is modest and should not be interpreted as a reliable production-ready prediction system.
- The dataset is downloaded separately from Kaggle and is not stored in this repository.

## Future Improvements

Possible extensions include:

- Collecting longitudinal user activity data.
- Adding application performance and crash information.
- Incorporating user feedback and satisfaction indicators.
- Improving feature selection and feature engineering.
- Testing class-imbalance strategies.
- Validating the models on independent datasets.

## Author

Add your name and relevant academic programme or institution here before publishing the repository.

## Disclaimer

This repository is an academic machine learning project. The models and results are intended for research and educational purposes and should not be used as the sole basis for decisions about individual users.
