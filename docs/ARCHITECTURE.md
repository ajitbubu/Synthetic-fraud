# System Architecture

## Components

1. **Frontend (React)** – SPA with form inputs, validation, and decision display.
2. **Backend (Flask)** – REST API, model serving, input validation.
3. **Models (sklearn)** – RandomForest classifier trained on synthetic data.
4. **Scripts** – Data generation, training, and testing utilities.
5. **CI/CD** – GitHub Actions for tests & build.
6. **Containerization** – Docker + optional Kubernetes manifests.

## Data Flow

User submits application → Frontend calls `/api/analyze-application` → Backend featurizes data → Model returns risk → Decision returned to UI.
