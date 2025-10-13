# 🐳 Docker Deployment Guide

This guide explains how to deploy the Syntegrity Fraud Detection System using Docker.

## 📋 Prerequisites

- **Docker** (version 20.10+)
- **Docker Compose** (version 2.0+)
- **8GB RAM** (recommended)
- **2GB free disk space**

### Install Docker

#### macOS
```bash
# Using Homebrew
brew install --cask docker

# Or download from: https://docs.docker.com/desktop/mac/install/
```

#### Linux (Ubuntu/Debian)
```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Install Docker Compose
sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose
```

#### Windows
Download Docker Desktop from: https://docs.docker.com/desktop/windows/install/

## 🚀 Quick Start

### Option 1: Using the Deployment Script (Recommended)

```bash
# Make script executable (if not already)
chmod +x docker-deploy.sh

# Start the application
./docker-deploy.sh up
```

### Option 2: Using Docker Compose Directly

```bash
# Build and start all services
docker-compose up --build -d

# Check status
docker-compose ps
```

## 📊 Access the Application

Once deployed, access the application at:

- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8002
- **Health Check**: http://localhost:8002/api/health

## 🛠️ Available Commands

### Using the Deployment Script

```bash
# Build Docker images
./docker-deploy.sh build

# Start the application
./docker-deploy.sh up

# Stop the application
./docker-deploy.sh down

# Restart the application
./docker-deploy.sh restart

# View logs
./docker-deploy.sh logs

# Check container status
./docker-deploy.sh status

# Clean up all Docker resources
./docker-deploy.sh clean

# Show help
./docker-deploy.sh help
```

### Using Docker Compose Directly

```bash
# Build images
docker-compose build

# Start services
docker-compose up -d

# Stop services
docker-compose down

# View logs
docker-compose logs -f

# Check status
docker-compose ps

# Restart a specific service
docker-compose restart backend
docker-compose restart frontend
```

## 🏗️ Architecture

The Docker setup includes:

### Backend Container (`syntegrity-backend`)
- **Base Image**: Python 3.9 slim
- **Port**: 8002
- **Features**:
  - Flask API server
  - Machine learning models
  - Fraud detection engine
  - Health checks
- **Volumes**:
  - `./models:/app/models` - ML models
  - `./data:/app/data` - Training data

### Frontend Container (`syntegrity-frontend`)
- **Base Image**: Node 18 Alpine + Nginx
- **Port**: 3000 (mapped to 80 inside container)
- **Features**:
  - React application
  - Nginx reverse proxy
  - API proxy to backend
  - Production optimized build

### Network
- **Custom bridge network**: `syntegrity-net`
- **Internal communication**: Backend accessible as `backend:8002`
- **External access**: Frontend proxies API calls to backend

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Security
SECRET_KEY=your-super-secret-key-here

# API Configuration
REACT_APP_API_URL=http://localhost:8002

# Flask Configuration
FLASK_ENV=production
FLASK_DEBUG=false
PORT=8002
```

### Port Configuration

Default ports:
- **Frontend**: 3000
- **Backend**: 8002

To change ports, modify `docker-compose.yml`:

```yaml
services:
  backend:
    ports:
      - "8003:8002"  # Change host port to 8003
  
  frontend:
    ports:
      - "3001:80"    # Change host port to 3001
```

## 📈 Monitoring & Logs

### View Logs
```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f backend
docker-compose logs -f frontend

# Last 100 lines
docker-compose logs --tail=100 backend
```

### Monitor Resources
```bash
# Container stats
docker stats

# Container status
docker-compose ps
```

### Health Checks
```bash
# Backend health
curl http://localhost:8002/api/health

# Check if frontend is serving
curl http://localhost:3000
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Port Already in Use
```bash
# Check what's using the port
lsof -ti:3000
lsof -ti:8002

# Kill the process
kill -9 $(lsof -ti:3000)
```

#### 2. Container Won't Start
```bash
# Check logs
docker-compose logs backend
docker-compose logs frontend

# Rebuild without cache
docker-compose build --no-cache
```

#### 3. Model Loading Issues
```bash
# Check if models directory exists
ls -la models/

# Recreate the model
docker-compose exec backend python create_ensemble_model.py
```

#### 4. Frontend Can't Connect to Backend
```bash
# Check backend is running
curl http://localhost:8002/api/health

# Check nginx configuration
docker-compose exec frontend cat /etc/nginx/conf.d/default.conf
```

### Reset Everything
```bash
# Stop and remove everything
./docker-deploy.sh clean

# Or manually
docker-compose down -v --rmi all
docker system prune -f

# Restart fresh
./docker-deploy.sh up
```

## 🔒 Security Considerations

### Production Deployment

1. **Change default secrets**:
   ```env
   SECRET_KEY=your-production-secret-key
   ```

2. **Use HTTPS**:
   - Configure SSL certificates
   - Update nginx configuration
   - Use secure headers

3. **Network security**:
   - Use Docker secrets for sensitive data
   - Limit container permissions
   - Use non-root users in containers

4. **Resource limits**:
   ```yaml
   services:
     backend:
       deploy:
         resources:
           limits:
             memory: 1G
             cpus: '0.5'
   ```

## 📦 Building for Production

### Multi-stage Build Optimization

The Dockerfiles are already optimized for production:

- **Frontend**: Multi-stage build with Nginx
- **Backend**: Minimal Python image with only required dependencies
- **Layer caching**: Optimized for faster rebuilds

### Performance Tuning

1. **Backend scaling**:
   ```yaml
   services:
     backend:
       deploy:
         replicas: 3
   ```

2. **Resource allocation**:
   ```yaml
   services:
     backend:
       deploy:
         resources:
           limits:
             memory: 2G
             cpus: '1.0'
           reservations:
             memory: 512M
             cpus: '0.25'
   ```

## 🚀 Deployment to Cloud

### Docker Hub

1. **Build and tag images**:
   ```bash
   docker build -t yourusername/syntegrity-backend ./backend
   docker build -t yourusername/syntegrity-frontend ./frontend
   ```

2. **Push to Docker Hub**:
   ```bash
   docker push yourusername/syntegrity-backend
   docker push yourusername/syntegrity-frontend
   ```

3. **Update docker-compose.yml**:
   ```yaml
   services:
     backend:
       image: yourusername/syntegrity-backend:latest
     frontend:
       image: yourusername/syntegrity-frontend:latest
   ```

### Cloud Platforms

- **AWS ECS**: Use the docker-compose.yml with ECS CLI
- **Google Cloud Run**: Deploy containers individually
- **Azure Container Instances**: Use docker-compose integration
- **DigitalOcean App Platform**: Direct docker-compose deployment

## 📞 Support

If you encounter issues:

1. Check the logs: `./docker-deploy.sh logs`
2. Verify health: `curl http://localhost:8002/api/health`
3. Reset everything: `./docker-deploy.sh clean && ./docker-deploy.sh up`
4. Check the troubleshooting section above

For more help, refer to the main README.md or create an issue in the repository.