
mlflow:
	nohup mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 > mlflow.log 2>&1 &

mlflow-stop:
	pkill -f "[m]lflow.server" || true
