.PHONY: mlflow mlflow-stop

mlflow:
	@nohup ./venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 > mlflow.log 2>&1 &
	@echo "MLflow demarre : http://127.0.0.1:5000 (compter 1 a 2 minutes, suivre avec : tail -f mlflow.log)"

mlflow-stop:
	@pkill -f "[m]lflow server" || true
	@for i in $$(seq 1 30); do pgrep -f "[m]lflow server" > /dev/null || break; sleep 2; done
	@echo "MLflow arrete"
