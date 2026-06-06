import mlflow, mlflow.xgboost

mlflow.set_experiment("fraud-detection-v2")

with mlflow.start_run(tags={
    "pipeline_run_id": os.environ["SAGEMAKER_PIPELINE_EXECUTION_ARN"],
    "dataset_version": dataset_version,
    "environment": "staging"}) as run:

    # Log hyperparameters
    mlflow.log_param({"n_estimators": 800, "max_depth": 8,
                       "scale_pos_weight": fraud_ratio})
    
    model_fit(X_train, y_train)

    # Log business metrics

    mlflow.log_metric(
        "aucpr": avg_precision_score(y_val, y_prob),
        "false_positive_rate": fp / (fp + tn),
        "net financial impact": compute_net_impact(y_val, y_pred)
        })
    
    mlflow.xgboost.log_model(model, "fraud-xgb",
        register_model_name="PayEdge-FraudModel")