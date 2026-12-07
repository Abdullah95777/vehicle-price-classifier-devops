# Python 3.13 matches the training environment, so the pickled
# scikit-learn / XGBoost pipeline loads with identical library versions.
FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py features.py ./
COPY model/ ./model/
EXPOSE 5000
CMD ["python", "app.py"]
