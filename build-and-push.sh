#!/bin/bash

# Simple build and push script for ajitbubu
set -e

echo "🐳 Building and pushing Syntegrity images for ajitbubu..."

# Check if logged in
if ! docker info | grep -q "Username: ajitbubu"; then
    echo "❌ Not logged in as ajitbubu. Please run:"
    echo "   docker login --username ajitbubu"
    exit 1
fi

echo "✅ Logged in as ajitbubu"

# Build backend
echo "🔨 Building backend image..."
docker build -t ajitbubu/syntegrity-backend:latest ./backend

# Build frontend  
echo "🔨 Building frontend image..."
docker build -t ajitbubu/syntegrity-frontend:latest ./frontend

# Push backend
echo "📤 Pushing backend image..."
docker push ajitbubu/syntegrity-backend:latest

# Push frontend
echo "📤 Pushing frontend image..."
docker push ajitbubu/syntegrity-frontend:latest

echo "🎉 Successfully pushed both images to Docker Hub!"
echo ""
echo "Your images are now available at:"
echo "  - https://hub.docker.com/r/ajitbubu/syntegrity-backend"
echo "  - https://hub.docker.com/r/ajitbubu/syntegrity-frontend"