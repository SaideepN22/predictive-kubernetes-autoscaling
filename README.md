# Predictive Kubernetes Autoscaling

A project exploring predictive workload forecasting and Kubernetes scaling for a Flask-based student application. It includes workload prediction experiments, Prometheus metrics collection, and scaling scripts.

## Project Structure

```text
app/          Flask application, templates, Dockerfile, Kubernetes manifests
prediction/   Workload data processing and forecasting experiments
scaler/       LSTM-based prediction and scaling integration
scaling/      Prophet-based scaling script
traffic/      Locust load-testing scripts
models/       Trained model artifacts
monitoring/   Prometheus monitoring configuration
kubernetes/   Kubernetes-related resources
reports/      Project reports and results
screenshots/  Project screenshots


```

## Components

- Flask application with student-record CRUD functionality and a Prometheus metrics endpoint.
- Forecasting experiments using ARIMA, LSTM, and Prophet.
- Prometheus-based workload metrics collection.
- Kubernetes deployment and service manifests.
- Locust scripts for generating test traffic.

## Local Flask App

Run from the repository root:

```bash
source venv/bin/activate

export FLASK_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export APP_USERNAME="admin"
export APP_PASSWORD="replace-with-a-private-password"

cd app
python app.py
```

The app listens on port `10000`. Open <http://127.0.0.1:10000>.

Set your own private password before running the app. Do not commit credentials or `.env` files.

## Python Dependencies

The Flask container dependencies are listed in `app/requirements.txt`.

The prediction and load-testing dependencies are listed in `requirements-ml.txt`. Install them in a suitable Python environment with:

```bash
python -m pip install -r requirements-ml.txt
```

TensorFlow and Prophet may require environment-specific setup; check their installation requirements for your platform.

## Docker

Build the Flask image using `app/` as the build context:

```bash
docker build -t student-app:local ./app
```

Run it with credentials supplied through environment variables:

```bash
docker run --rm -p 10000:10000 \
  -e FLASK_SECRET_KEY="$FLASK_SECRET_KEY" \
  -e APP_USERNAME="$APP_USERNAME" \
  -e APP_PASSWORD="$APP_PASSWORD" \
  student-app:local
```

## Kubernetes

The manifests currently define the application Deployment and NodePort Service:

```bash
kubectl apply -f app/deployment.yaml
kubectl apply -f app/service.yaml
```

The Deployment image and runtime environment must be configured for your own image and credentials before deploying.

## Security and Data

- Do not commit passwords, secret keys, `.env` files, or real student information.
- The local SQLite database is excluded from Git.
- Use Kubernetes Secrets or another secret-management mechanism for deployment credentials.

## System Architecture

![Predictive Kubernetes Autoscaling Architecture](images/System%20Architecture.png)
