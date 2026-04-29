"""
Simple script to run the NABTA backend
Run with: python run.py
"""

import subprocess
import sys
import os

def main():
    print("="*60)
    print("🌿 NABTA Backend Launcher")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists("models/plant_disease_model.h5"):
        print("\n⚠️ WARNING: plant_disease_model.h5 not found in models/ folder")
        print("   Please copy your trained model to: models/plant_disease_model.h5")
    
    # Check if knowledge base exists
    if not os.path.exists("data/crops_knowledge_base.txt"):
        print("\n⚠️ WARNING: crops_knowledge_base.txt not found in data/ folder")
        print("   Please create the knowledge base file")
    
    print("\n🚀 Starting server...")
    print("💡 API will be available at: http://localhost:8000")
    print("📚 API Documentation: http://localhost:8000/docs")
    print("\nPress Ctrl+C to stop\n")
    
    # Run the server
    subprocess.run([sys.executable, "-m", "backend.main"])

if __name__ == "__main__":
    main()