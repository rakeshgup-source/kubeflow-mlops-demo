from kfp import dsl
from kfp import compiler
from kfp.dsl import Input, Output, Dataset, Model, Metrics

# Step 1: Load dataset
@dsl.component(base_image="python:3.10", packages_to_install=["scikit-learn", "pandas"])
def load_data(dataset_out: Output[Dataset]):
    from sklearn.datasets import load_iris

    iris = load_iris(as_frame=True)
    iris.frame.to_csv(dataset_out.path, index=False)

# Step 2: Train model and save as model.joblib for KServe
@dsl.component(base_image="python:3.10", packages_to_install=["scikit-learn", "pandas", "joblib"])
def train_model(
    dataset_in: Input[Dataset],
    model_out: Output[Model],
    metrics_out: Output[Metrics]
):
    import os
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

    # KServe sklearnserver requires model.joblib inside the storageUri directory
    os.makedirs(model_out.path, exist_ok=True)
    joblib.dump(clf, os.path.join(model_out.path, "model.joblib"))

# Step 3: Deploy real KServe InferenceService on Kubernetes
@dsl.component(base_image="python:3.10", packages_to_install=["kubernetes"])
def deploy_model(trained_model: Input[Model]):
    from kubernetes import client, config
    from kubernetes.client.rest import ApiException

    config.load_incluster_config()
    api = client.CustomObjectsApi()

    namespace = "kubeflow"
    name = "iris-classifier"

    isvc_manifest = {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            "name": name,
            "namespace": namespace,
        },
        "spec": {
            "predictor": {
                "serviceAccountName": "kserve-sa",
                "model": {
                    "modelFormat": {"name": "sklearn"},
                    "storageUri": trained_model.uri.replace("minio://", "s3://"),
                }
            }
        }
    }

    try:
        api.get_namespaced_custom_object(
            group="serving.kserve.io",
            version="v1beta1",
            namespace=namespace,
            plural="inferenceservices",
            name=name
        )
        api.patch_namespaced_custom_object(
            group="serving.kserve.io",
            version="v1beta1",
            namespace=namespace,
            plural="inferenceservices",
            name=name,
            body=isvc_manifest
        )
        print(f"Updated live KServe InferenceService '{name}' with URI: {trained_model.uri}")
    except ApiException as e:
        if e.status == 404:
            api.create_namespaced_custom_object(
                group="serving.kserve.io",
                version="v1beta1",
                namespace=namespace,
                plural="inferenceservices",
                body=isvc_manifest
            )
            print(f"Created live KServe InferenceService '{name}' with URI: {trained_model.uri}")
        else:
            raise

@dsl.pipeline(
    name="iris-ci-cd-pipeline",
    description="Trains Scikit-Learn model and deploys live KServe InferenceService"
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
