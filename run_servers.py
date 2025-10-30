"""
Script to run both frontend and backend servers
"""
import os
import subprocess
import sys
from pathlib import Path

def check_dependencies():
    """Check if all required dependencies are installed"""
    try:
        import streamlit
        import torch
        import ultralytics
        print("✅ Backend dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e.name}")
        print("Installing dependencies...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        return False

def run_frontend():
    """Run the React frontend"""
    frontend_dir = Path("frontend")
    if not frontend_dir.exists():
        print("❌ Frontend directory not found")
        return False
    
    # Install frontend dependencies if needed
    if not (frontend_dir / "node_modules").exists():
        print("Installing frontend dependencies...")
        subprocess.run(["npm", "install"], cwd=frontend_dir)
    
    # Start frontend development server
    subprocess.Popen(["npm", "run", "dev"], cwd=frontend_dir)
    print("✅ Frontend server started")
    return True

def run_backend():
    """Run the Streamlit backend"""
    if not Path("waste_detector_app.py").exists():
        print("❌ Backend application not found")
        return False
    
    # Start Streamlit server
    subprocess.Popen([sys.executable, "-m", "streamlit", "run", "waste_detector_app.py"])
    print("✅ Backend server started")
    return True

def main():
    """Main function to run both servers"""
    print("Starting Waste Detection Application...")
    
    # Check and install dependencies
    if not check_dependencies():
        print("❌ Failed to install dependencies")
        return
    
    # Run frontend
    if not run_frontend():
        print("❌ Failed to start frontend")
        return
    
    # Run backend
    if not run_backend():
        print("❌ Failed to start backend")
        return
    
    print("\n✨ Application is running!")
    print("Frontend: http://localhost:3000")
    print("Backend: http://localhost:8501")
    print("\nPress Ctrl+C to stop all servers")
    
    try:
        # Keep the script running
        while True:
            input()
    except KeyboardInterrupt:
        print("\nShutting down servers...")

if __name__ == "__main__":
    main()