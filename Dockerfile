# Use a lightweight Python base image
FROM python:3.10-slim

# Ensure Python output is not buffered and no .pyc files are written
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory inside the container
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source code and model artifacts
COPY src ./src
COPY models ./models

# Expose Flask default port
EXPOSE 5000

# Start the Flask application
CMD ["python", "src/app.py"]
