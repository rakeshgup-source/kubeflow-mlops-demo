
from kfp import dsl
from kfp import compiler
from kfp.dsl import Input, Output, Dataset, Model, Metrics

# Step 1: Load dataset
@dsl.component(base_image="python:3.10", packages_to_install=["scikit-learn", "pandas"])
def load_data(dataset_out: Output[Dataset]):
    from sklearn.datasets import load_iris

    iris = load_iris(as_frame=True)
    iris.frame.to_csv(dataset_out.path, index=False)

# Step 2: Train model and log accuracy metric to Kubeflow UI
@dsl.component(base_image="python:3.10", packages_to_install=["scikit-learn", "pandas", "joblib"])
def train_model(
    dataset_in: Input[Dataset],
    model_out: Output[Model],
    metrics_out: Output[Metrics]
):
    import pandas as pd
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    df = pd.read_csv(dataset_in.path)
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    metrics_out.log_metric("accuracy", float(acc))

    # Saves model artifact to SeaweedFS object storage
    joblib.dump(clf, model_out.path)

# Step 3: Verify & simulate model deployment
@dsl.component(base_image="python:3.10", packages_to_install=["joblib", "scikit-learn"])
def deploy_model(trained_model: Input[Model]):
    import joblib

    model = joblib.load(trained_model.path)
    sample_prediction = model.predict([[5.1, 3.5, 1.4, 0.2]])
    print(f"Model loaded from: {trained_model.uri}")
    print(f"Deployment smoke-test prediction: {sample_prediction[0]}")

# Connect steps into a pipeline DAG
@dsl.pipeline(
    name="iris-ci-cd-pipeline",
    description="End-to-end training and deployment pipeline triggered via GitHub Actions"
)
def ml_pipeline():
    data_task = load_data()
    train_task = train_model(dataset_in=data_task.outputs["dataset_out"])
    deploy_model(trained_model=train_task.outputs["model_out"])

if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=ml_pipeline,
        package_path="pipeline.yaml"
    )
    print("Compiled pipeline.yaml successfully!")

# Trigger CI/CD
