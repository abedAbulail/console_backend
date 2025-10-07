from fastapi import FastAPI, File,Header, UploadFile, HTTPException, status,Request
from supabase import Client, create_client
from openai import OpenAI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi.security import OAuth2PasswordBearer
from datetime import datetime
import uuid
import re
import hashlib
import bcrypt
import os
from dotenv import load_dotenv
import requests

load_dotenv()


class Data(BaseModel):
    question: str
    response: str
    key: str
    like: bool


class DataFeedback(BaseModel):
    question: str
    response: str
    like: bool
    key: str
    correct_answer: str


class Register(BaseModel):
    email: str
    password: str
    username: str
    key: str


class Login(BaseModel):
    email: str
    password: str


url = os.getenv("url")
api_key = os.getenv("api_key")
openai_api_key = os.getenv("openai_api_key")

# for jwt
secret_key = os.getenv("secret_key")
algorithm = os.getenv("algorithm")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")


# hash pass
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto",bcrypt__truncate_error=False)

# oauth 2
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")



def hash_password(password: str) -> str:
    """Hash a password using bcrypt"""
    # Convert password to bytes and hash it
    password_bytes = password.encode("utf-8")
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password_bytes, salt)
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against a hash"""
    password_bytes = plain_password.encode("utf-8")
    hashed_bytes = hashed_password.encode("utf-8")
    return bcrypt.checkpw(password_bytes, hashed_bytes)


def create_token(data: dict):
    return jwt.encode(data, secret_key, algorithm=algorithm)


def decode_token(token: str):
    try:
        return jwt.decode(token, secret_key, algorithms=[algorithm])
    except JWTError:
        raise HTTPException(status_code=401, detail="invalid token")


supabase: Client = create_client(url, api_key)


client = OpenAI(api_key=openai_api_key)


app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def ask(chat_history: str, number: str):
    system_prompt = """
        You are an expert real estate assistant. Your task is to analyze a conversation between a user and a chatbot.
        From the chat history, generate a JSON report containing the following fields:
        1. user_intent: Describe the property or type of real estate the user is interested in.
        2. user_mood: Indicate if the user seems happy, frustrated, or neutral.
        3. probability_to_buy: Estimate a percentage probability (0-100%) that the user will buy a property, based on the conversation.
        Always base your answers only on the provided chat history. Return the output strictly in JSON format.
        """

    user_prompt = f"""
            Here is the chat history:

                {chat_history}
            """

    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    print(res.choices[0].message.content)


@app.get("/")
def hello():
    return "hello"


@app.post("/login")
def login(data: Login):
    res = supabase.table("user").select("*").eq("email", data.email).execute()

    # Check if user exists
    if not res.data or len(res.data) == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Email not found"
        )

    user = res.data[0]

    # Verify password
    if not verify_password(data.password, user["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid password"
        )

    # Create JWT
    token = create_token({"sub": user["email"]})
    print(token)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"email": user["email"], "username": user["username"]},
    }


@app.post("/register")
def register(data: Register):
    res = supabase.table("user").select("*").eq("email", data.email).execute()

    if res.data and len(res.data) > 0:
        raise HTTPException(status_code=400, detail="Email already exists")

    hashed_password = hash_password(data.password)

    user = (
        supabase.table("user")
        .insert(
            {
                "username": data.username,
                "email": data.email,
                "password": hashed_password,
                "key": data.key,
            }
        )
        .execute()
    )

    token = create_token({"sub": data.email})

    return {"access_token": token, "user_data": user.data[0]}


@app.get("/chats")
def chats(num: str):
    response = supabase.table("whatsapp_chat").select("*").execute()

    grouped = {}
    for chat in response.data:
        number = chat["number"]
        if number not in grouped:
            grouped[number] = []
        grouped[number].append(chat)

    for i in grouped.keys():
        ask(grouped[i], i)
    return grouped[num]


@app.post("/like")
def handel_like(data: Data):
    res = (
        supabase.table("testing")
        .insert(
            {
                "question": data.question,
                "response": data.response,
                "like": True,
                "key": data.key,
            }
        )
        .execute()
    )
    return {"status": "ok", "data": res.data}


@app.post("/dislike")
def handel_like(data: DataFeedback):
    res = (
        supabase.table("testing")
        .insert(
            {
                "question": data.question,
                "response": data.response,
                "like": False,
                "corrected_response": data.correct_answer,
                "key": data.key,
            }
        )
        .execute()
    )
    return {"status": "ok", "data": res.data}


class Key(BaseModel):
    key: str


@app.post("/history")
def history(key:Key):

    res = supabase.table("testing").select("*").eq("key",key.key).order("id", desc=True).execute()
    print(res)
    return res.data


def chunking(text: str, size: int = 500, overlab: int = 100):
    start = 0
    chunks = []
    while start < len(text):
        end = start + size
        chunk = text[start:end]
        chunks.append(chunk)
        start = start + size - overlab

        supabase.table("chunks").insert({"chunk": chunk, "size": len(chunk)}).execute()

    return chunks


def get_current_user(token: str):
    """Decode token and return the user info"""
    try:
        payload = jwt.decode(token, secret_key, algorithms=[algorithm])
        return payload  # contains e.g. {"id": 1, "email": "..."}
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


@app.post("/getinfo")
def get_key(request:Request):
    token = request.headers.get("token")
    print(token)
    if not token:
        raise HTTPException(status_code=401, detail="Missing token")

    user_data = get_current_user(token)

    print(user_data)
    email = user_data.get("sub")

    if not email:
        raise HTTPException(status_code=401, detail="Invalid token data")

    res = supabase.table("user").select("key").eq("email", email).execute()
    key = res.data[0]["key"]

    collection_data = (
        supabase.table("collection").select("name").eq("id", key).single().execute()
    )

    collection_name = collection_data.data["name"]
    if not res.data or len(res.data) == 0:
        raise HTTPException(status_code=404, detail="User not found")

    return {
        "key": res.data[0]["key"],
        "email": email,
        "collection_name": collection_name,
    }


def chunking(text: str, size: int = 500, overlap: int = 100):
    start = 0
    chunks = []
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = start + size - overlap
    return chunks


@app.post("/upload")
async def upload(file: UploadFile = File(...), authorization: str = Header(...)):
    # Get token
    token = authorization.replace("Bearer ", "")

    # Decode JWT to get user email
    user_info = decode_token(token)
    email = user_info.get("sub")

    if not email:
        raise HTTPException(status_code=401, detail="Invalid token")

    # Get user's collection name from database
    user_data = (
        supabase.table("user")
        .select("key")
        .eq("email", email)
        .single()
        .execute()
    )

    user_key = user_data.data["key"]  # ✅ extract the key value

    collection_data = (
        supabase.table("collection")
        .select("name")
        .eq("id", user_key)
        .single()
        .execute()
    )

    collection_name=collection_data.data["name"]
    if not user_data.data:
        raise HTTPException(status_code=404, detail="User not found")

   

    # Read and clean text
    content = await file.read()
    text = content.decode("utf-8")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9.,!?;:\s\u0600-\u06ff]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Create chunks
    chunks = chunking(text, 500, 100)

    # Upload to Qdrant
    points = []
    for i, chunk in enumerate(chunks):
        # Create embedding
        emb = client.embeddings.create(
            model="text-embedding-3-small", input=chunk
        )

        # Create point
        point = {
            "id": str(uuid.uuid4()),
            "vector": emb.data[0].embedding,
            "payload": {
                "content": chunk,
                "title": f"Chunk {i+1}",
                "language": (
                    "AR" if any("\u0600" <= c <= "\u06ff" for c in chunk) else "EN"
                ),
                "content_type": "text_chunk",
                "metadata": {
                    "source": file.filename,
                    "line": i + 1,
                },
            },
        }
        points.append(point)

    # Upload to Qdrant
    requests.put(
        f"{QDRANT_URL}/collections/{collection_name}/points?wait=true",
        headers={"api-key": QDRANT_API_KEY, "Content-Type": "application/json"},
        json={"points": points},
    )

    return {"status": "success", "chunks": len(chunks), "collection": collection_name}
