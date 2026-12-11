import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
from prefect import flow, task

from main import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

from model_pipeline import log_evaluation, log_training

FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
]


def run_tool(*args):
    subprocess.run([sys.executable, "-m", *args], check=True)


REPO = "git@github.com:Ikam2/ikram-soula-4DAS_I14-ml_project.git"


@task
def fetch_task(target="."):
    if (Path(target) / ".git").exists():
        cmd = ["git", "-C", target, "pull", "--rebase", "--autostash"]
    else:
        cmd = ["git", "clone", REPO, target]
    subprocess.run(cmd, check=True)


@task
def install_task():
    run_tool("pip", "install", "-r", "requirements.txt")


@task
def format_task():
    run_tool("black", *FILES)


@task
def quality_task():
    run_tool("flake8", "--max-line-length=120", *FILES)


@task
def security_task():
    run_tool("bandit", "-ll", *FILES)


@task
def prepare_task():
    return prepare_data()


@task
def train_task(
    x_train, y_train, n_estimators=600, max_depth=3, learning_rate=0.02, run_name=None
):
    model = train_model(
        x_train,
        y_train,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
    )
    params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
    }
    run_id = log_training(model, x_train, y_train, params, run_name)
    return model, run_id


@task
def save_task(model):
    save_model(model)


@task
def load_task():
    return load_model()


@task
def evaluate_task(model, x_test, y_test, run_id=None):
    if run_id:
        log_evaluation(model, x_test, y_test, run_id)
    else:
        evaluate_model(model, x_test, y_test)


@task
def predict_task(x_test):
    scores = predict(x_test)
    series = pd.Series(scores, index=x_test.index, name="risk_score")
    series.to_csv("predictions.csv")


@task
def test_task():
    run_tool("pytest", "-q", "test_model_pipeline.py")


@flow(name="install")
def install_flow():
    install_task()


@flow(name="code", log_prints=True)
def code_flow():
    format_task()
    quality_task()
    security_task()
    test_task()


@flow(name="all", log_prints=True)
def all_flow(n_estimators=600, max_depth=3, learning_rate=0.02, run_name=None):
    fetch_task()
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    start_mlflow_task()
    model, run_id = train_task(
        x_train, y_train, n_estimators, max_depth, learning_rate, run_name
    )
    save_task(model)
    evaluate_task(model, x_test, y_test, run_id)


@flow(name="train", log_prints=True)
def train_flow(n_estimators=600, max_depth=3, learning_rate=0.02, run_name=None):
    x_train, x_test, y_train, y_test = prepare_task()
    start_mlflow_task()
    model, run_id = train_task(
        x_train, y_train, n_estimators, max_depth, learning_rate, run_name
    )
    save_task(model)
    evaluate_task(model, x_test, y_test, run_id)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    _, x_test, _, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, x_test, y_test)


@flow(name="predict", log_prints=True)
def predict_flow():
    _, x_test, _, _ = prepare_task()
    predict_task(x_test)


@task
def api_task():
    run_tool(
        "uvicorn", "app:app", "--reload", "--host", "0.0.0.0", "--port", "8000"
    )  # nosec B104


@task
def ui_task():
    run_tool("streamlit", "run", "streamlit_app.py", "--server.port", "8501")


@flow(name="api")
def api_flow():
    api_task()


@flow(name="ui")
def ui_flow():
    ui_task()


FLOWS = {
    "api": api_flow,
    "ui": ui_flow,
    "install": install_flow,
    "code": code_flow,
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
}


@task
def start_mlflow_task():
    """Démarre le serveur MLflow s'il ne répond pas sur le port 5000."""
    import socket
    import subprocess
    import time

    def running():
        with socket.socket() as sock:
            return sock.connect_ex(("127.0.0.1", 5000)) == 0

    if running():
        print("MLflow tourne déjà")
        return
    subprocess.run(["make", "mlflow"], check=True)
    for _ in range(60):
        if running():
            print("MLflow démarré")
            return
        time.sleep(1)
    raise RuntimeError("MLflow ne répond pas, voir mlflow.log")


@flow(name="mlflow")
def mlflow_flow():
    start_mlflow_task()


FLOWS["mlflow"] = mlflow_flow


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS, required=True)
    parser.add_argument("--n-estimators", type=int, default=600)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    if args.flow in ("all", "train", "entrainement"):
        FLOWS[args.flow](
            args.n_estimators, args.max_depth, args.learning_rate, args.run_name
        )
    else:
        FLOWS[args.flow]()
