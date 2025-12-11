# Dockerfile

# Stage 1: Build Environment Setup
# Use a lightweight official Python image suitable for machine learning
FROM python:3.9-slim as base

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies needed for visualization and I/O
RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Stage 2: Install Python Dependencies
FROM base as final

# Copy only the requirements file first to leverage Docker layer caching
COPY requirements.txt /app/

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire source code (src) and data configuration files
# The code needs to be in a directory structure that works relative to the app.
COPY src/ /app/src/
COPY data/ /app/data/
COPY models/ /app/models/
COPY notebooks/ /app/notebooks/

# Set the entry point to simplify client/server startup commands
# We will use this to run both the server and the clients
ENTRYPOINT ["python"]

# Default command: Instructions on how to run (will be overridden in K8s)
CMD ["--help"]

# Note: The server listens on 8081, but we usually map this externally in K8s
EXPOSE 8081