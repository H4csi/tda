from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
import os
from difflib import SequenceMatcher
from typing import Optional, List

app = FastAPI(title="Islamic Bot API")

# CORS - biar bisa diakses dari frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Ganti "*" dengan domain frontend kamu di production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Konfigurasi Gemini
GEMINI_API_KEY = "AIzaSyCf0tOfIcUNCQZ-RMcA1nKzsTnV_mgHfa4"  # Ganti dengan API key kamu
client = genai.Client(api_key=GEMINI_API_KEY)

# Path dataset
DATASET_PATH = "dataset/"

# Models untuk request/response
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    success: bool
    message: str
    response: str
    sources: List[str] = []

class HealthResponse(BaseModel):
    status: str

# Fungsi load dataset
def load_dataset():
    """Load semua file txt dari folder dataset (ayat, surat, hadits, dll)"""
    dataset = []
    try:
        if not os.path.exists(DATASET_PATH):
            os.makedirs(DATASET_PATH)
            print(f"⚠️  Folder {DATASET_PATH} dibuat. Masukkan file txt dataset kamu.")
            return dataset
            
        for filename in os.listdir(DATASET_PATH):
            if filename.endswith('.txt'):
                filepath = os.path.join(DATASET_PATH, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    dataset.append({
                        'file': filename,
                        'content': content
                    })
        
        print(f"✅ Loaded {len(dataset)} dataset files")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
    
    return dataset

def search_dataset(query: str, dataset: list, max_results: int = 3):
    """Cari ayat/surat yang relevan dari dataset"""
    results = []
    query_lower = query.lower()
    
    # Keywords untuk search yang lebih spesifik
    search_keywords = query_lower.split()
    
    for data in dataset:
        content_lower = data['content'].lower()
        content_lines = data['content'].split('\n')
        
        # Cari berdasarkan keyword match
        for i, line in enumerate(content_lines):
            line_lower = line.lower()
            
            # Kalau ada keyword yang match
            match_count = sum(1 for keyword in search_keywords if keyword in line_lower)
            
            if match_count > 0:
                # Ambil konteks sekitar baris yang match (3 baris sebelum dan sesudah)
                start_idx = max(0, i - 3)
                end_idx = min(len(content_lines), i + 4)
                context = '\n'.join(content_lines[start_idx:end_idx])
                
                results.append({
                    'file': data['file'],
                    'snippet': context[:800],  # Ambil max 800 karakter
                    'relevance': match_count
                })
        
        # Similarity check untuk keseluruhan dokumen
        similarity = SequenceMatcher(None, query_lower, content_lower[:2000]).ratio()
        if similarity > 0.2:
            results.append({
                'file': data['file'],
                'snippet': data['content'][:800],
                'relevance': similarity
            })
    
    # Sort berdasarkan relevance dan ambil top results
    results = sorted(results, key=lambda x: x['relevance'], reverse=True)
    
    # Remove duplikat berdasarkan file
    seen_files = set()
    unique_results = []
    for result in results:
        if result['file'] not in seen_files:
            seen_files.add(result['file'])
            unique_results.append(result)
    
    return unique_results[:max_results]

@app.get("/", response_model=dict)
async def root():
    """Endpoint root untuk cek API"""
    return {
        "status": "running",
        "message": "Islamic Bot API with FastAPI",
        "version": "1.0",
        "endpoints": {
            "GET /": "API Info",
            "GET /health": "Health Check",
            "POST /chat": "Chat with AI (body: {message: string})"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint
    
    Request body:
    {
        "message": "Apa itu sholat tahajud?"
    }
    """
    try:
        if not request.message or request.message.strip() == "":
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        
        # Load dataset
        dataset = load_dataset()
        
        # Cari ayat/surat yang relevan
        relevant_data = search_dataset(request.message, dataset)
        
        # Buat context dari dataset
        context = ""
        sources = []
        
        if relevant_data:
            context = "📚 Referensi dari dataset:\n\n"
            for idx, item in enumerate(relevant_data, 1):
                context += f"[{idx}] Dari {item['file']}:\n{item['snippet']}\n\n"
                sources.append(item['file'])
        
        # Buat prompt untuk Gemini
        prompt = f"""Kamu adalah asisten AI yang membantu menjawab pertanyaan seputar Islam.

{context if context else "ℹ️ Tidak ada referensi spesifik dari dataset, gunakan pengetahuan umum Islam."}

❓ Pertanyaan user: {request.message}

📝 Instruksi:
1. Jika ada referensi dari dataset, PRIORITASKAN dan kutip ayat/hadits yang relevan
2. Sebutkan nomor surat dan ayat jika ada (misal: QS. Al-Baqarah: 183)
3. Tambahkan penjelasan kamu sendiri untuk memperkaya jawaban
4. Gunakan bahasa Indonesia yang santai dan mudah dipahami
5. Jika tidak ada referensi, jawab dari pengetahuan umum Islam dengan jelas
6. Berikan contoh konkret jika memungkinkan

Jawaban:"""

        # Kirim ke Gemini
        response = client.models.generate_content(
            model='gemini-2.0-flash-exp',
            contents=prompt
        )
        
        ai_response = response.text
        
        return ChatResponse(
            success=True,
            message=request.message,
            response=ai_response,
            sources=sources
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

# Startup event
@app.on_event("startup")
async def startup_event():
    """Run saat aplikasi start"""
    print("=" * 50)
    print("🚀 Islamic Bot API Starting...")
    print("=" * 50)
    
    # Cek folder dataset
    if not os.path.exists(DATASET_PATH):
        os.makedirs(DATASET_PATH)
        print(f"📁 Folder '{DATASET_PATH}' dibuat.")
        print(f"⚠️  Silakan masukkan file .txt (ayat, surat, hadits) ke folder tersebut.")
    else:
        # Load dataset untuk cek
        dataset = load_dataset()
        if len(dataset) == 0:
            print(f"⚠️  Folder '{DATASET_PATH}' kosong!")
            print(f"📝 Masukkan file .txt berisi ayat/surat/hadits ke folder tersebut.")
        else:
            print(f"✅ Dataset loaded: {len(dataset)} files")
            for data in dataset:
                print(f"   - {data['file']}")
    
    print("=" * 50)
    print("✅ API Ready!")
    print("📍 Docs: http://localhost:8000/docs")
    print("=" * 50)