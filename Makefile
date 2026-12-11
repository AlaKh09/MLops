.PHONY: mlflow mlflow-stop

PYTHON ?= venv/bin/python

mlflow:
	$(PYTHON) mlflow_server.py start

mlflow-stop:
	$(PYTHON) mlflow_server.py stop
