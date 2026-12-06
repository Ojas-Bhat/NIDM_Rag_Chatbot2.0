# NIDM Knowledge Assistant V2 - FastAPI Backend with Auth
import os
import shutil
import secrets
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends, Header
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pymongo import MongoClient

# Import your existing RAG pipeline
from cb import retrieve_relevant_chunks, generate_answer_async
from datapop3 import process_pdf, build_indices, collection

app = FastAPI(title="NIDM Knowledge Assistant V2", version="2.0.0")

# ------------------------------
# Static Frontend
# ------------------------------
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ------------------------------
# MongoDB
# ------------------------------
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "disaster_hub")

mongo_client = MongoClient(MONGO_URI)
db = mongo_client[DB_NAME]
users_col = db["users"]
sessions_col = db["sessions"]
docs_col = db[COLL_NAME if (COLL_NAME := "documents") else "documents"]

# Indexes
users_col.create_index("email", unique=True)
sessions_col.create_index("token", unique=True)
sessions_col.create_index("expires_at", expireAfterSeconds=0)

# ------------------------------
# Password helpers (mirrors app.py)
# ------------------------------
def hash_password(password: str) -> dict:
    try:
        import bcrypt
        salt = bcrypt.gensalt()
        hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
        return {"algo": "bcrypt", "hash": hashed.decode("utf-8")}
    except Exception:
        salt = os.urandom(16).hex()
        hashed = hashlib.sha256((salt + password).encode("utf-8")).hexdigest()
        return {"algo": "sha256", "salt": salt, "hash": hashed}

def verify_password(plain_password: str, stored: dict) -> bool:
    if not isinstance(stored, dict):
        return False
    algo = stored.get("algo", "sha256")
    if algo == "bcrypt":
        try:
            import bcrypt
            return bcrypt.checkpw(plain_password.encode("utf-8"), stored["hash"].encode("utf-8"))
        except Exception:
            return False
    elif algo == "sha256":
        salt = stored.get("salt", "")
        expected = stored.get("hash", "")
        return hashlib.sha256((salt + plain_password).encode("utf-8")).hexdigest() == expected
    return False

# ------------------------------
# Session / Auth
# ------------------------------
def create_session(email: str, role: str) -> str:
    token = secrets.token_urlsafe(32)
    expires_at = datetime.utcnow() + timedelta(days=7)
    sessions_col.insert_one({
        "token": token,
        "user_id": email,
        "role": role,
        "expires_at": expires_at
    })
    return token

def get_current_user(authorization: Optional[str] = Header(None)):
    """Return current user dict or None."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization.split(" ", 1)[1]
    session = sessions_col.find_one({
        "token": token,
        "expires_at": {"$gt": datetime.utcnow()}
    })
    if not session:
        return None
    user = users_col.find_one({"email": session["user_id"]})
    if not user:
        return None
    return {
        "email": user.get("email"),
        "name": user.get("name"),
        "role": user.get("role", "User")
    }

def require_auth(user = Depends(get_current_user)):
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    return user

def require_admin(user = Depends(get_current_user)):
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    if user.get("role") != "Admin":
        raise HTTPException(status_code=403, detail="Admin access required for uploads.")
    return user

# ------------------------------
# Pydantic models
# ------------------------------
class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    confirm_password: str
    invite_code: Optional[str] = None

class LoginRequest(BaseModel):
    email: str
    password: str

# ------------------------------
# Routes
# ------------------------------
@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))

@app.post("/api/v1/login")
async def login(req: LoginRequest):
    user = users_col.find_one({"email": req.email.strip().lower()})
    if not user or not verify_password(req.password, user.get("password", {})):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_session(user["email"], user.get("role", "User"))
    return {
        "token": token,
        "role": user.get("role", "User"),
        "name": user.get("name", "User")
    }

@app.get("/api/v1/me")
async def me(user = Depends(get_current_user)):
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user

@app.post("/api/v1/logout")
async def logout(authorization: Optional[str] = Header(None)):
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ", 1)[1]
        sessions_col.delete_one({"token": token})
    return {"message": "Logged out"}

@app.get("/api/v1/health")
async def health():
    return {"status": "healthy"}

# ---- Protected: Query ----
@app.post("/api/v1/query")
async def query_endpoint(req: QueryRequest, user = Depends(require_auth)):
    try:
        retrieved = retrieve_relevant_chunks(req.question, top_k=req.top_k)
        result = await generate_answer_async(req.question, retrieved)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---- Protected: Documents (any logged-in user) ----
@app.get("/api/v1/documents")
async def list_documents(user = Depends(require_auth)):
    try:
        docs = list(docs_col.find({}, {"_id": 0, "filename": 1, "metadata": 1}))
        seen = set()
        unique_docs = []
        for d in docs:
            fname = d.get("filename")
            if fname not in seen:
                seen.add(fname)
                unique_docs.append({
                    "filename": fname,
                    "disaster": d.get("metadata", {}).get("disaster", "Unknown"),
                    "year": d.get("metadata", {}).get("year", "N/A"),
                    "uploaded_at": d.get("metadata", {}).get("uploaded_at", "N/A")
                })
        return unique_docs
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---- ADMIN ONLY: Upload ----
@app.post("/api/v1/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user = Depends(require_admin)
):
    if not file.filename or not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    upload_dir = Path("data")
    upload_dir.mkdir(exist_ok=True)
    file_path = upload_dir / file.filename

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    def background_ingest(path: str):
        try:
            process_pdf(path)
            build_indices(verbose=False)
        except Exception as e:
            print(f"Background ingestion failed: {e}")

    background_tasks.add_task(background_ingest, str(file_path))
    return {
        "message": f"File '{file.filename}' uploaded successfully and is being processed in the background.",
        "uploaded_by": user["email"]
    }

# ---- Stats (auth required) ----
@app.get("/api/v1/stats")
async def stats(user = Depends(require_auth)):
    total_chunks = collection.count_documents({})
    return {
        "total_chunks": total_chunks,
        "avg_relevance": 0.85,
        "avg_faithfulness": 0.90,
        "avg_accuracy": 0.70
    }
@app.post("/api/v1/register")
async def register(req: RegisterRequest):
    # passwords must match
    if req.password != req.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match")

    # email must be unique
    if users_col.find_one({"email": req.email.strip().lower()}):
        raise HTTPException(status_code=409, detail="Email already registered")

    # admin gate: invite code must match the env variable
    admin_invite = os.getenv("ADMIN_INVITE_CODE")
    role = "Admin" if (req.invite_code and req.invite_code == admin_invite) else "User"

    # hash and store
    pwd_hash = hash_password(req.password)
    users_col.insert_one({
        "name": req.name.strip(),
        "email": req.email.strip().lower(),
        "password": pwd_hash,
        "role": role,
        "created_at": datetime.utcnow().isoformat()
    })

    return {"message": "Account created successfully"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)