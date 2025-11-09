# api/users_chats.py - Integrated with Gemini AI & Dataset

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from firebase_config import db  # Klien Firestore
from .auth import get_current_user_data  # Dependency Auth
from typing import List, Optional
from google.cloud import firestore  # Untuk SERVER_TIMESTAMP
from google import genai  # Gemini AI
import os
from difflib import SequenceMatcher

router = APIRouter(tags=["Users, Conversations & Messages (Prompt/Answer)"])

# -----------------------------------------------------------------
# --- KONFIGURASI GEMINI AI & DATASET ---
# -----------------------------------------------------------------

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
client = genai.Client(api_key=GEMINI_API_KEY)

# Path dataset (relatif dari root project)
DATASET_PATH = "dataset/"

def load_dataset():
    """Load semua file txt dari folder dataset"""
    dataset = []
    try:
        if not os.path.exists(DATASET_PATH):
            print(f"⚠️ Folder {DATASET_PATH} tidak ditemukan!")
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
    
    search_keywords = query_lower.split()
    
    for data in dataset:
        content_lower = data['content'].lower()
        content_lines = data['content'].split('\n')
        
        for i, line in enumerate(content_lines):
            line_lower = line.lower()
            match_count = sum(1 for keyword in search_keywords if keyword in line_lower)
            
            if match_count > 0:
                start_idx = max(0, i - 3)
                end_idx = min(len(content_lines), i + 4)
                context = '\n'.join(content_lines[start_idx:end_idx])
                
                results.append({
                    'file': data['file'],
                    'snippet': context[:800],
                    'relevance': match_count
                })
        
        similarity = SequenceMatcher(None, query_lower, content_lower[:2000]).ratio()
        if similarity > 0.2:
            results.append({
                'file': data['file'],
                'snippet': data['content'][:800],
                'relevance': similarity
            })
    
    results = sorted(results, key=lambda x: x['relevance'], reverse=True)
    
    seen_files = set()
    unique_results = []
    for result in results:
        if result['file'] not in seen_files:
            seen_files.add(result['file'])
            unique_results.append(result)
    
    return unique_results[:max_results]

def get_ai_response(prompt_text: str) -> dict:
    """
    Kirim prompt ke Gemini AI dengan context dari dataset
    Returns: {"answer_text": str, "sources": list}
    """
    try:
        # Load dataset
        dataset = load_dataset()
        
        # Cari konten relevan
        relevant_data = search_dataset(prompt_text, dataset)
        
        # Buat context dari dataset
        context = ""
        sources = []
        
        if relevant_data:
            context = "📚 Referensi dari dataset:\n\n"
            for idx, item in enumerate(relevant_data, 1):
                context += f"[{idx}] Dari {item['file']}:\n{item['snippet']}\n\n"
                sources.append(item['file'])
        
        # Buat prompt untuk Gemini
        full_prompt = f"""Kamu adalah asisten AI yang membantu menjawab pertanyaan seputar Islam.

{context if context else "ℹ️ Tidak ada referensi spesifik dari dataset, gunakan pengetahuan umum Islam."}

❓ Pertanyaan user: {prompt_text}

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
            contents=full_prompt
        )
        
        return {
            "answer_text": response.text,
            "sources": sources
        }
    
    except Exception as e:
        print(f"❌ Error calling Gemini AI: {e}")
        return {
            "answer_text": f"Maaf, terjadi kesalahan saat memproses pertanyaan: {str(e)}",
            "sources": []
        }

# -----------------------------------------------------------------
# --- KONSTANTA NAMA KOLEKSI FIREBASE ---
# -----------------------------------------------------------------

USERS_COLLECTION = "users"
CONVERSATIONS_COLLECTION = "conversations"
PROMPTS_COLLECTION = "prompts"
ANSWERS_COLLECTION = "answers"

# -----------------------------------------------------------------
# --- MODEL PYDANTIC ---
# -----------------------------------------------------------------

class UserProfile(BaseModel):
    username: str
    photo_url: Optional[str] = None

class Conversation(BaseModel):
    user_id: str
    title: str

class Prompt(BaseModel):
    conversation_id: str
    sender_uid: str
    prompt_text: str

class Answer(BaseModel):
    conversation_id: str
    prompt_id: str
    answer_text: str
    sources: Optional[List[str]] = []

# -----------------------------------------------------------------
# --- ENDPOINT ROOT & DEBUG ---
# -----------------------------------------------------------------

@router.get("")
def api_root():
    return {"message": "API v1 OK"}

@router.get("/debug/me")
def debug_me(user_data: dict = Depends(get_current_user_data)):
    """Debug endpoint untuk verifikasi token"""
    return user_data

# -----------------------------------------------------------------
# --- ENDPOINT USER ---
# -----------------------------------------------------------------

@router.post("/users/register", status_code=status.HTTP_201_CREATED)
def register_user_profile(profile: UserProfile, user_data: dict = Depends(get_current_user_data)):
    """Mendaftarkan/memperbarui profil pengguna"""
    user_uid = user_data.get('uid')
    
    try:
        data_to_save = profile.model_dump()
        data_to_save['email'] = user_data.get('email')
        
        db.collection(USERS_COLLECTION).document(user_uid).set(data_to_save)
        return {"id": user_uid, **data_to_save}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

@router.get("/users/me")
def get_my_profile(user_data: dict = Depends(get_current_user_data)):
    """Mengambil detail profil pengguna saat ini"""
    user_uid = user_data.get('uid')
    doc = db.collection(USERS_COLLECTION).document(user_uid).get()
    
    if not doc.exists:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, 
                            detail="Profil pengguna belum terdaftar di Firestore.")
        
    return {"id": doc.id, **doc.to_dict()}

# -----------------------------------------------------------------
# --- ENDPOINT CONVERSATIONS ---
# -----------------------------------------------------------------

@router.post("/conversations", status_code=status.HTTP_201_CREATED)
def create_conversation(conv: Conversation, user_data: dict = Depends(get_current_user_data)):
    """Membuat obrolan baru (Conversation)"""
    if conv.user_id != user_data.get('uid'):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, 
                            detail="Anda tidak diizinkan membuat obrolan atas nama pengguna lain.")
    
    try:
        data_for_response = conv.model_dump()
        data_for_db = data_for_response.copy()
        data_for_db['created_at'] = firestore.SERVER_TIMESTAMP
        
        doc_ref = db.collection(CONVERSATIONS_COLLECTION).document()
        doc_ref.set(data_for_db)
        
        return {"conversation_id": doc_ref.id, **data_for_response}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

@router.get("/conversations", response_model=List[dict])
def get_my_conversations(user_data: dict = Depends(get_current_user_data)):
    """Mengambil semua obrolan yang dibuat oleh pengguna saat ini"""
    user_uid = user_data.get('uid')
    conversations = []
    
    stream = db.collection(CONVERSATIONS_COLLECTION)\
               .where('user_id', '==', user_uid)\
               .order_by('created_at', direction=firestore.Query.DESCENDING)\
               .stream()
    
    for doc in stream:
        conversations.append({"conversation_id": doc.id, **doc.to_dict()})
        
    return conversations

# -----------------------------------------------------------------
# --- ENDPOINT PROMPTS (INTEGRATED WITH GEMINI AI) ---
# -----------------------------------------------------------------

@router.post("/prompts", status_code=status.HTTP_201_CREATED)
def post_prompt(prmt: Prompt, user_data: dict = Depends(get_current_user_data)):
    """
    Mengirim Prompt baru dan mendapatkan jawaban dari Gemini AI dengan dataset
    """
    sender_uid = user_data.get('uid')
    
    # Validasi sender
    if prmt.sender_uid != sender_uid:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, 
                            detail="ID pengirim prompt tidak cocok dengan pengguna yang terotentikasi.")
    
    try:
        # 1. Simpan Prompt ke Firestore
        data_prompt = prmt.model_dump()
        data_prompt['timestamp'] = firestore.SERVER_TIMESTAMP 
        
        doc_ref_prompt = db.collection(PROMPTS_COLLECTION).document()
        doc_ref_prompt.set(data_prompt)
        prompt_id = doc_ref_prompt.id
        
        print(f"✅ Prompt saved: {prompt_id}")

        # 2. Dapatkan jawaban dari Gemini AI dengan dataset
        ai_result = get_ai_response(prmt.prompt_text)
        
        print(f"✅ AI Response received. Sources: {ai_result['sources']}")
        
        # 3. Simpan Answer ke Firestore
        data_answer = {
            "conversation_id": prmt.conversation_id,
            "prompt_id": prompt_id,
            "answer_text": ai_result["answer_text"],
            "sources": ai_result["sources"],
            "timestamp": firestore.SERVER_TIMESTAMP
        }
        
        doc_ref_answer = db.collection(ANSWERS_COLLECTION).document()
        doc_ref_answer.set(data_answer)
        answer_id = doc_ref_answer.id
        
        print(f"✅ Answer saved: {answer_id}")
        
        return {
            "prompt_id": prompt_id, 
            "answer_id": answer_id,
            "conversation_id": prmt.conversation_id,
            "answer_text": ai_result["answer_text"],
            "sources": ai_result["sources"],
            "status": "success"
        }
    except Exception as e:
        print(f"❌ Error in post_prompt: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

# -----------------------------------------------------------------
# --- ENDPOINT HISTORY ---
# -----------------------------------------------------------------

@router.get("/history/{conversation_id}", response_model=List[dict])
def get_conversation_history(conversation_id: str, user_data: dict = Depends(get_current_user_data)):
    """Mengambil semua pasangan Prompt dan Answer untuk conversation_id tertentu"""
    
    # Ambil semua Prompt
    prompts_stream = db.collection(PROMPTS_COLLECTION)\
                   .where('conversation_id', '==', conversation_id)\
                   .order_by('timestamp')\
                   .stream()
    
    prompts_map = {doc.id: doc.to_dict() for doc in prompts_stream}
    prompt_ids = list(prompts_map.keys())

    if not prompt_ids:
        return []

    if len(prompt_ids) > 100:
        raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, 
                          detail="Terlalu banyak prompt. Batas 100.")

    # Ambil semua Answer
    answers_stream = db.collection(ANSWERS_COLLECTION)\
                   .where('conversation_id', '==', conversation_id)\
                   .where('prompt_id', 'in', prompt_ids)\
                   .order_by('timestamp')\
                   .stream()
    
    answers_map = {}
    for doc in answers_stream:
        data = doc.to_dict()
        answers_map[data['prompt_id']] = {"answer_id": doc.id, **data}
    
    # Gabungkan Prompt dan Answer
    history = []
    
    for prompt_id, prompt_data in prompts_map.items():
        answer_data = answers_map.get(prompt_id)
        
        history.append({
            "type": "prompt",
            "id": prompt_id,
            "text": prompt_data.get('prompt_text'),
            "timestamp": prompt_data.get('timestamp')
        })
        
        if answer_data:
            history.append({
                "type": "answer",
                "id": answer_data['answer_id'],
                "text": answer_data.get('answer_text'),
                "sources": answer_data.get('sources', []),
                "timestamp": answer_data.get('timestamp')
            })
    
    history.sort(key=lambda x: x['timestamp'] if x['timestamp'] else 0)

    return history