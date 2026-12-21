# PHP backend: the model is evaluated in pure PHP from model.json
# (exported from the trained scikit-learn/XGBoost pipeline by ml/export_model.py).
FROM php:8.4-cli
WORKDIR /app
COPY src/ ./src/
COPY public/ ./public/
COPY model/model.json model/metrics.json ./model/
# PHP's built-in web server; several workers so requests are served in parallel.
ENV PHP_CLI_SERVER_WORKERS=4
EXPOSE 5000
CMD ["php", "-S", "0.0.0.0:5000", "public/index.php"]
