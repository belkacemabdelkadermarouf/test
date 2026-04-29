"""
NABTA Backend API - Complete Working Version
Combines Disease Detection + RAG Chatbot
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Optional
import os
import tempfile
from pathlib import Path

# Import modules
from disease_detector import PlantDiseaseDetector
from rag_chatbot import NABTAChatbot

# Initialize FastAPI
app = FastAPI(
    title="NABTA - AI Agricultural Assistant",
    description="Crop disease detection and RAG chatbot for Algerian farmers",
    version="1.0.0"
)

# Enable CORS for Flutter app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ Set Paths ============
# Get the directory where this file is located
BASE_DIR = Path(__file__).parent.parent

MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.h5"
KNOWLEDGE_BASE_PATH = BASE_DIR / "data" / "crops_knowledge_base.txt"

print("\n" + "="*60)
print("🚀 Starting NABTA Backend Server")
print("="*60)
print(f"📁 Base directory: {BASE_DIR}")
print(f"📁 Model path: {MODEL_PATH}")
print(f"📁 Knowledge base: {KNOWLEDGE_BASE_PATH}")
print("="*60)

# ============ Initialize Models ============

# Initialize disease detector
if MODEL_PATH.exists():
    detector = PlantDiseaseDetector(str(MODEL_PATH))
else:
    print(f"⚠️ WARNING: Model not found at {MODEL_PATH}")
    print("   Please place your plant_disease_model.h5 in the models/ folder")
    detector = None

# Initialize RAG chatbot
if KNOWLEDGE_BASE_PATH.exists():
    chatbot = NABTAChatbot(str(KNOWLEDGE_BASE_PATH))
else:
    print(f"⚠️ WARNING: Knowledge base not found at {KNOWLEDGE_BASE_PATH}")
    print("   Please create crops_knowledge_base.txt in the data/ folder")
    chatbot = None

print("\n✅ Server initialization complete!\n")

# ============ Request/Response Models ============

class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, str]] = []

class ChatResponse(BaseModel):
    response: str

class DiseaseResponse(BaseModel):
    status: str
    disease: Optional[str] = None
    confidence: Optional[float] = None
    crop: Optional[str] = None
    treatment: Optional[str] = None
    message: Optional[str] = None

# ============ API Endpoints ============

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "name": "NABTA API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": detector is not None,
        "chatbot_loaded": chatbot is not None,
        "endpoints": {
            "/": "GET - This information",
            "/health": "GET - Server health check",
            "/chat": "POST - Send message to chatbot",
            "/detect-disease": "POST - Detect disease from image",
            "/detect-and-advise": "POST - Detect disease and get treatment advice"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": detector is not None,
        "chatbot_loaded": chatbot is not None,
        "model_path": str(MODEL_PATH) if MODEL_PATH.exists() else "not found",
        "knowledge_base_path": str(KNOWLEDGE_BASE_PATH) if KNOWLEDGE_BASE_PATH.exists() else "not found"
    }

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Send a message to NABTA chatbot
    Supports Darija, French, and Arabic
    """
    if chatbot is None:
        raise HTTPException(status_code=503, detail="Chatbot not available")
    
    try:
        response = chatbot.chat(request.message, request.history)
        return ChatResponse(response=response)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-disease")
async def detect_disease(file: UploadFile = File(...)):
    """
    Upload a plant leaf image for disease detection
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Disease detector not available")
    
    # Check file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Create temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = tmp_file.name
    
    try:
        # Predict disease
        result = detector.predict(tmp_path)
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.post("/detect-and-advise")
async def detect_and_advise(file: UploadFile = File(...)):
    """
    Detect disease AND get treatment advice from chatbot
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Disease detector not available")
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = tmp_file.name
    
    try:
        # Detect disease
        result = detector.predict(tmp_path)
        
        if result['status'] == 'identified' and chatbot:
            # Get detailed treatment advice from chatbot
            question = f"What is the best treatment for {result['disease']}? Please explain in simple terms for a farmer."
            advice = chatbot.chat(question, [])
            result['detailed_advice'] = advice
        
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.post("/crop-query")
async def crop_query(crop_name: str, question: str):
    """
    Ask a question about a specific crop
    """
    if chatbot is None:
        raise HTTPException(status_code=503, detail="Chatbot not available")
    
    result = chatbot.chat(f"Crop: {crop_name}\nQuestion: {question}", [])
    return {"response": result}

# ============ Run Server ============

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("🚀 Server is starting...")
    print("="*60)
    print("\n📌 API Documentation: http://localhost:8000/docs")
    print("📌 Interactive API: http://localhost:8000/redoc")
    print("📌 Health Check: http://localhost:8000/health")
    print("\n💡 Test the API with:")
    print("   curl http://localhost:8000/health")
    print("\nPress Ctrl+C to stop\n")
    
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        reload=True
    )