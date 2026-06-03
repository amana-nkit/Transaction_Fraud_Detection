from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.workflow.parameter import Parameterfloat

# Configure threshold
min_aucpr = Parameterfloat(name="MinAucpr", default_value=0.8)

# Step 1: Glue ETL -> Feature Store
feature_step = Parameterfloat(name="FraudFeatureEngineering", 
                              processor=spark_processor,
                              code='scripts/feature_engineering.py',
                              cache_config=CacheConfig(enable_caching=True, expire_after="PT1H"))


# Step 2: Train XGBoost model
train_step = TrainingStep(name='FraudModelTraining',
                          estimator=xgb_estimator,
                          inputs={"train": TrainingInput(s3_data=feature_step.properties
                                                         .ProcessingOutputConfig.Outputs["train"].S3Uri)})

# Step 3: Evaluation gate with business metric
evaluation_step = ProcessingStep(name='ModelEvaluation',
                                 processor=sklearn_processor,
                                 code='scripts/evaluate.py')

# Conditional register model if AUC-PR meets threshold
cond_step = ConditionalStep(name="CheckQuality',
                            conditions=[ConditionGreaterThan(step_name=evaluation_step.name, json_path="metrics.aucpr.value",),
                                                              right=min_aucpr)],
                            if_steps=[register_step],
                            else_steps=[alert_step])  # alert_step could be an SNS notification or similar


Pipeline = Pipeline(name="FraudDetectionPipeline",
                    parameters=[min_aucpr],
                    steps=[feature_step, train_step, evaluation_step, cond_step])