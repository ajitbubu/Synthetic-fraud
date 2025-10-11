.PHONY: help install run-backend run-frontend test docker-up docker-down clean

help:
	@echo "Available commands:"
	@echo "  make install        - Install all dependencies"
	@echo "  make run-backend    - Run Flask backend"
	@echo "  make run-frontend   - Run React frontend"
	@echo "  make test           - Run all tests"
	@echo "  make docker-up      - Start with Docker Compose"
	@echo "  make docker-down    - Stop Docker containers"
	@echo "  make clean          - Clean build artifacts"

install:
	cd backend && pip install -r requirements.txt
	cd frontend && npm install

run-backend:
	cd backend && python app.py

run-frontend:
	cd frontend && npm start

test:
	cd backend && pytest test_app.py -v
	cd frontend && CI=true npm test -- --watchAll=false || true

docker-up:
	docker-compose up --build

docker-down:
	docker-compose down

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf backend/.pytest_cache
	rm -rf frontend/node_modules
	rm -rf frontend/build
