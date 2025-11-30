# MLOps Week 9 Assignment: Model Fairness & Explainability with SHAP

This repository contains the pipeline for an MLOps experiment focused on **Responsible AI**. Instead of simply training a model, this pipeline incorporates fairness auditing (using Fairlearn) and model explainability (using SHAP) to ensure the model is not only accurate but also transparent and unbiased.

## Overview

The core goal of this project is to move beyond aggregate accuracy and understand **how** the model makes decisions and **who** it might be biased against. The pipeline automatically:

1.  **Simulates Sensitive Data**: Injects a random `location` attribute (0 or 1) into the Iris dataset to simulate a protected group.
2.  **Trains a Model**: Trains a `DecisionTreeClassifier` using `GridSearchCV`.
3.  **Audits Fairness**: Uses `Fairlearn` to calculate performance differences between the two "locations" to check for bias.
4.  **Generates Explanations**: Uses `SHAP` (SHapley Additive exPlanations) to create visual explanations for global feature importance and local predictions.
5.  **Granular Evaluation**: Calculates specific performance metrics (Precision, Recall, F1) strictly for the `virginica` class.
6.  **Logs Everything**: All metrics, parameters, and **image artifacts** (plots) are logged to MLflow.

##  Repository Structure

* **`model_train.py`**: The main orchestration script that handles data loading, training, fairness calculation, SHAP plotting, and MLflow logging.
* **`data/iris.csv`**: The source dataset.
* **`requirements.txt`**: Dependencies (including `shap`, `fairlearn`, `mlflow`, `scikit-learn`, `matplotlib`).
* **`README.md`**: Project documentation.

##  How It Works

The experiment flow in `model_train.py` is as follows:

1.  **Setup**: Connects to the MLflow tracking server (e.g., `http://34.28.8.97:5000`).
2.  **Data Augmentation**: Loads `iris.csv` and adds a random `location` column. This serves as our "sensitive attribute" for the fairness check.
3.  **Training**: A Decision Tree is trained via Grid Search.
4.  **Granular Metrics**: The script calculates `precision`, `recall`, and `f1-score` specifically for the **Virginica** class to see how well the model identifies that specific flower type.
5.  **Fairness Audit**: It compares accuracy between `location=0` and `location=1`. A high difference indicates potential bias (even if the attribute is random noise, it's good to verify the model ignores it).
6.  **Explainability (SHAP)**:
    * **Waterfall Plot**: Explains *why* the model made a specific prediction for the first sample in the test set.
    * **Beeswarm Plot**: Shows how features impact the model globally (positive vs. negative impact).
    * **Bar Plot**: Shows the absolute importance of each feature.
    * *All plots are saved as PNGs and uploaded as MLflow Artifacts.*

##  How to Analyze the Results

The primary output is viewed in the **MLflow UI**.

1.  **Metrics**:
    * Check `test_accuracy` for overall performance.
    * Check `virginica_f1` to see how well the model handles the specific target class.
    * Check `accuracy_difference_location`. Ideally, this should be close to **0.0**, meaning the model treats both locations equally.

2.  **Artifacts (The "Visuals")**:
    * Click on a specific Run in MLflow.
    * Scroll down to the **"Artifacts"** section.
    * You will see the generated images:
        * `shap_waterfall_single_sample.png`: Local interpretability.
        * `shap_beeswarm_virginica.png`: Global feature impact.
        * `shap_bar_virginica.png`: Feature importance ranking.

##  Key Takeaways

* **Fairness**: We ensure the model isn't learning spurious correlations from the random `location` feature.
* **Transparency**: We can explain exactly which features (e.g., Petal Length) drive the model to predict "Virginica."
* **Specificity**: We track class-level metrics rather than just a single global accuracy score.