#!/bin/bash

# Syntegrity - Docker Image Publishing Script

set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Configuration
DOCKER_USERNAME=${1:-"yourusername"}
VERSION=${2:-"latest"}
BACKEND_IMAGE="$DOCKER_USERNAME/syntegrity-backend"
FRONTEND_IMAGE="$DOCKER_USERNAME/syntegrity-frontend"

if [ "$DOCKER_USERNAME" = "yourusername" ]; then
    print_error "Please provide your Docker Hub username!"
    echo "Usage: $0 <docker-username> [version]"
    echo "Example: $0 learningdebunked latest"
    exit 1
fi

print_status "Publishing Syntegrity Docker Images"
echo "Docker Username: $DOCKER_USERNAME"
echo "Version: $VERSION"
echo "Backend Image: $BACKEND_IMAGE:$VERSION"
echo "Frontend Image: $FRONTEND_IMAGE:$VERSION"
echo ""

# Check if logged in to Docker Hub
if ! docker info | grep -q "Username"; then
    print_warning "Not logged in to Docker Hub. Please login first:"
    docker login
fi

# Build backend image
print_status "Building backend image..."
docker build -t "$BACKEND_IMAGE:$VERSION" ./backend
if [ $? -eq 0 ]; then
    print_success "Backend image built successfully"
else
    print_error "Failed to build backend image"
    exit 1
fi

# Build frontend image
print_status "Building frontend image..."
docker build -t "$FRONTEND_IMAGE:$VERSION" ./frontend
if [ $? -eq 0 ]; then
    print_success "Frontend image built successfully"
else
    print_error "Failed to build frontend image"
    exit 1
fi

# Push backend image
print_status "Pushing backend image to Docker Hub..."
docker push "$BACKEND_IMAGE:$VERSION"
if [ $? -eq 0 ]; then
    print_success "Backend image pushed successfully"
else
    print_error "Failed to push backend image"
    exit 1
fi

# Push frontend image
print_status "Pushing frontend image to Docker Hub..."
docker push "$FRONTEND_IMAGE:$VERSION"
if [ $? -eq 0 ]; then
    print_success "Frontend image pushed successfully"
else
    print_error "Failed to push frontend image"
    exit 1
fi

print_success "All images published successfully!"
echo ""
echo "🐳 Your images are now available on Docker Hub:"
echo "   Backend: https://hub.docker.com/r/$DOCKER_USERNAME/syntegrity-backend"
echo "   Frontend: https://hub.docker.com/r/$DOCKER_USERNAME/syntegrity-frontend"
echo ""
echo "📦 To use these images, update your docker-compose.yml:"
echo "   backend:"
echo "     image: $BACKEND_IMAGE:$VERSION"
echo "   frontend:"
echo "     image: $FRONTEND_IMAGE:$VERSION"
echo ""
echo "🚀 Others can now deploy your app with:"
echo "   docker-compose up"