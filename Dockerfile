# Multi‑stage Docker build for Warm Lambda AI
# Stage 1: Build the React frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# Build for production
RUN npm run build

# Stage 2: Runtime for FastAPI backend
FROM python:3.11-slim AS runtime
WORKDIR /app
# Install system dependencies (if any)
RUN apt-get update && apt-get install -y --no-install-recommends gcc libpq-dev && rm -rf /var/lib/apt/lists/*
# Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Copy backend source code
COPY src/ ./src/
COPY api/ ./api/
# Copy built frontend assets
COPY --from=frontend-builder /app/dist ./frontend/dist
# Expose FastAPI default port
EXPOSE 8000
# Command to run the API (serves static files from /frontend/dist)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
