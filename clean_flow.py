import shutil
from pathlib import Path

from prefect import flow, task


@task
def clean_task():
    for name in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(name, ignore_errors=True)
    Path("predictions.csv").unlink(missing_ok=True)


@flow(name="clean")
def clean_flow():
    clean_task()
