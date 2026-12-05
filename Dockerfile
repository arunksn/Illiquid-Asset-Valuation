FROM python:3.11.11-slim
WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY src ./src
COPY tests ./tests
CMD ["python", "-m", "src.cli", "--rows", "5000", "--output", "artifacts"]
