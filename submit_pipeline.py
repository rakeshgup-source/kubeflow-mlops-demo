
import os
from kfp.client import Client

def main():
    kubeflow_host = os.environ.get("KUBEFLOW_HOST", "http://localhost:8080")
    print(f"Connecting to Kubeflow at: {kubeflow_host}")

    client = Client(host=kubeflow_host)

    run = client.create_run_from_pipeline_package(
        pipeline_file="pipeline.yaml",
        experiment_name="github-actions-mlops",
        run_name="ci-cd-iris-run"
    )
    print(f"Pipeline submitted successfully! Run ID: {run.run_id}")

if __name__ == "__main__":
    main()
