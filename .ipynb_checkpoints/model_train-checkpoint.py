Project_Id = "keen-phalanx-473718-p1"
Location = "us-central1"  
Bucket_URI = "gs://mlops-course-keen-phalanx-473718-p1"

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
# Updated imports for specific metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow
import mlflow.sklearn
import sys
import shap
from fairlearn.metrics import MetricFrame, selection_rate

# --- MLflow Setup ---
mlflow.set_tracking_uri("http://34.135.111.65:5000/") 
mlflow.sklearn.autolog(
    registered_model_name="fairness-iris-classifier",
    log_models=True
)

# --- Load Data ---
try:
    data = pd.read_csv("./data/iris.csv")
except FileNotFoundError:
    print("Error: './data/iris.csv' not found.")
    sys.exit(1)

# --- Add 'Location' Attribute ---
np.random.seed(42) 
data['location'] = np.random.randint(0, 2, size=len(data))
print("Added 'location' attribute.")

# --- Split Data ---
X = data[['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'location']]
y = data['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=55
)

# --- Hyperparameter Grid ---
param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': [2, 5]
}

# ====================================================================
# EXPERIMENT: FAIRNESS + SHAP + VIRGINICA METRICS
# ====================================================================
run_name = "Iris_Virginica_Metrics_And_Plots"

with mlflow.start_run(run_name=run_name) as run:
    print(f"\n--- Starting Run: {run_name} (Run ID: {run.info.run_id}) ---")
    
    # 1. Train Model
    model = DecisionTreeClassifier(random_state=1)
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
    
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    # 2. Predictions & Overall Accuracy
    y_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    mlflow.log_metric("test_accuracy", test_accuracy)
    print(f"Overall Test Accuracy: {test_accuracy:.3f}")

    # --- NEW: Specific Metrics for Class 'virginica' ---
    print("\n--- Calculating Metrics for Class: Virginica ---")
    # We use labels=['virginica'] and average=None to extract metrics ONLY for that class
    # The result is an array with 1 element, so we select index [0]
    vir_precision = precision_score(y_test, y_pred, labels=['virginica'], average=None)[0]
    vir_recall = recall_score(y_test, y_pred, labels=['virginica'], average=None)[0]
    vir_f1 = f1_score(y_test, y_pred, labels=['virginica'], average=None)[0]

    mlflow.log_metric("virginica_precision", vir_precision)
    mlflow.log_metric("virginica_recall", vir_recall)
    mlflow.log_metric("virginica_f1", vir_f1)
    
    print(f"Virginica Precision: {vir_precision:.3f}")
    print(f"Virginica Recall:    {vir_recall:.3f}")
    print(f"Virginica F1 Score:  {vir_f1:.3f}")

    # 3. Fairlearn Integration
    print("\n--- Calculating Fairness Metrics ---")
    metrics = {
        'accuracy': accuracy_score,
        'selection_rate': selection_rate 
    }
    grouped_metric = MetricFrame(
        metrics=metrics,
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=X_test['location']
    )
    
    acc_diff = grouped_metric.difference(method='between_groups')['accuracy']
    mlflow.log_metric("accuracy_difference_location", acc_diff)
    print(f"Accuracy Difference: {acc_diff:.4f}")

    # 4. SHAP Explanation & Plot Logging
    print("\n--- Generating and Saving SHAP Plots ---")
    
    # Create the explainer
    explainer = shap.Explainer(best_model)
    shap_values = explainer(X_test)
    
    # Note: shap_values shape is (n_samples, n_features, n_classes)
    # Class index 2 corresponds to 'virginica' in the sorted species list
    
    # --- Plot 1: Waterfall Plot (SINGLE SAMPLE Explanation) ---
    plot_filename_1 = "shap_waterfall_single_sample.png"
    plt.figure() 
    # taking the first sample [0], all features [:], for virginica class [2]
    shap.plots.waterfall(shap_values[0, :, 2], show=False) 
    plt.savefig(plot_filename_1, bbox_inches='tight')
    plt.close()
    mlflow.log_artifact(plot_filename_1)
    print(f"Logged: {plot_filename_1}")

    # --- Plot 2: Beeswarm Plot (GLOBAL Explanation) ---
    plot_filename_2 = "shap_beeswarm_virginica.png"
    plt.figure()
    # taking all samples [...], for virginica class [2]
    shap.plots.beeswarm(shap_values[..., 2], show=False)
    plt.savefig(plot_filename_2, bbox_inches='tight')
    plt.close()
    mlflow.log_artifact(plot_filename_2)
    print(f"Logged: {plot_filename_2}")

    # --- Plot 3: Bar Plot (Global Feature Importance) ---
    plot_filename_3 = "shap_bar_virginica.png"
    plt.figure()
    # taking all samples [...], for virginica class [2]
    shap.plots.bar(shap_values[..., 2], show=False)
    plt.savefig(plot_filename_3, bbox_inches='tight')
    plt.close()
    mlflow.log_artifact(plot_filename_3)
    print(f"Logged: {plot_filename_3}")
    
    # Cleanup local files
    # for f in [plot_filename_1, plot_filename_2, plot_filename_3]:
    #     if os.path.exists(f):
    #         os.remove(f)

print("\n--- Run Complete. Check MLflow UI. ---")