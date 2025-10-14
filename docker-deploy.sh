#!/bin/bash

# Syntegrity Fraud Detection System - Docker Deployment Script

set -e

echo "🚀 Syntegrity Fraud Detection System - Docker Deployment"
echo "========================================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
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

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    print_error "Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

# Function to show usage
show_usage() {
    echo "Usage: $0 [COMMAND] [ENVIRONMENT]"
    echo ""
    echo "Commands:"
    echo "  build     Build Docker images"
    echo "  up        Start the application"
    echo "  down      Stop the application"
    echo "  restart   Restart the application"
    echo "  logs      Show application logs"
    echo "  clean     Clean up Docker resources"
    echo "  status    Show container status"
    echo ""
    echo "Environments:"
    echo "  dev       Development mode (default)"
    echo "  prod      Production mode"
    echo ""
    echo "Examples:"
    echo "  $0 up dev        # Start in development mode"
    echo "  $0 up prod       # Start in production mode"
    echo "  $0 build         # Build images"
    echo "  $0 logs          # View logs"
}

# Parse command line arguments
COMMAND=${1:-up}

case $COMMAND in
    "build")
        print_status "Building Docker images..."
        docker-compose build --no-cache
        print_success "Docker images built successfully!"
        ;;
    
    "up")
        ENVIRONMENT=${2:-dev}
        print_status "Starting Syntegrity Fraud Detection System (${ENVIRONMENT} mode)..."
        
        # Create models directory if it doesn't exist
        mkdir -p models data
        
        # Choose compose file based on environment
        case $ENVIRONMENT in
            "dev"|"development")
                COMPOSE_FILE="docker-compose.yml -f docker-compose.dev.yml"
                ;;
            "prod"|"production")
                COMPOSE_FILE="docker-compose.prod.yml"
                ;;
            *)
                COMPOSE_FILE="docker-compose.yml"
                ;;
        esac
        
        # Build and start containers
        docker-compose -f $COMPOSE_FILE up --build -d
        
        print_status "Waiting for services to be ready..."
        sleep 15
        
        # Check if services are running
        if docker-compose -f $COMPOSE_FILE ps | grep -q "Up"; then
            print_success "Application started successfully!"
            echo ""
            echo "🌐 Access the application:"
            echo "   Frontend: http://localhost:${FRONTEND_PORT:-3000}"
            echo "   Backend API: http://localhost:${BACKEND_PORT:-8002}"
            echo "   Health Check: http://localhost:${BACKEND_PORT:-8002}/api/health"
            echo ""
            echo "📊 To view logs: $0 logs"
            echo "🛑 To stop: $0 down"
        else
            print_error "Failed to start some services. Check logs with: $0 logs"
            exit 1
        fi
        ;;
    
    "down")
        print_status "Stopping Syntegrity Fraud Detection System..."
        docker-compose down
        print_success "Application stopped successfully!"
        ;;
    
    "restart")
        print_status "Restarting Syntegrity Fraud Detection System..."
        docker-compose down
        docker-compose up --build -d
        print_success "Application restarted successfully!"
        ;;
    
    "logs")
        print_status "Showing application logs (Press Ctrl+C to exit)..."
        docker-compose logs -f
        ;;
    
    "clean")
        print_warning "This will remove all containers, images, and volumes. Are you sure? (y/N)"
        read -r response
        if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
            print_status "Cleaning up Docker resources..."
            docker-compose down -v --rmi all --remove-orphans
            docker system prune -f
            print_success "Cleanup completed!"
        else
            print_status "Cleanup cancelled."
        fi
        ;;
    
    "status")
        print_status "Container status:"
        docker-compose ps
        echo ""
        print_status "Resource usage:"
        docker stats --no-stream
        ;;
    
    "help"|"-h"|"--help")
        show_usage
        ;;
    
    *)
        print_error "Unknown command: $COMMAND"
        show_usage
        exit 1
        ;;
esac