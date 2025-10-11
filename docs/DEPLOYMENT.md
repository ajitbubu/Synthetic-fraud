# Deployment Guide

## Docker Compose

```bash
docker-compose up --build
```

## Kubernetes

Build and push your backend image and update `kubernetes/deployment.yaml` image value.

```bash
kubectl apply -f kubernetes/deployment.yaml
```

## GitHub Actions

A basic CI pipeline runs tests for backend and frontend and can be extended to deploy.
