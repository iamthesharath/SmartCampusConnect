from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import os
import json
import logging
import datetime
from pathlib import Path
from difflib import get_close_matches
from dotenv import load_dotenv
from groq import Groq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ---------------- LOAD ENV ----------------
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent.resolve()   # absolute — works on Pi with systemd/cron

# ---------------- LOAD FAISS ----------------
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
try:
    db = FAISS.load_local(
        str(BASE_DIR / "faiss_db"),
        embeddings,
        allow_dangerous_deserialization=True
    )
    log.info("FAISS database loaded successfully.")
except Exception as e:
    log.warning(f"FAISS not loaded (will skip vector search): {e}")
    db = None

# ---------------- ANSWER CACHE ----------------
_answer_cache: dict[str, str] = {}

# ---------------- SYNONYM / QUERY EXPANSION MAP ----------------
SYNONYMS = {
    "hod": "head of department",
    "head": "head of department",
    "class tutor": "faculty",
    "tutor": "faculty",
    "prof": "professor",
    "cse": "computer science and engineering",
    "ece": "electronics and communication engineering",
    "eee": "electrical and electronics engineering",
    "mech": "mechanical engineering",
    "civil": "civil engineering",
    "it": "information technology",
    "aids": "artificial intelligence and data science",
    "aiml": "artificial intelligence and machine learning",
    "ai&ml": "artificial intelligence and machine learning",
    "ai & ml": "artificial intelligence and machine learning",
    "bsc": "bachelor of science",
    "btech": "bachelor of technology",
    "mtech": "master of technology",
    "mba": "master of business administration",
    "lib": "library",
    "admin": "administration",
    "hostel": "accommodation",
    "canteen": "food court",
    "fest": "festival",
    "dept": "department",
}

def expand_query(query: str) -> str:
    q = query.lower()
    for short, full in SYNONYMS.items():
        if short in q:
            q = q.replace(short, full)
    return q

# ---------------- HELPERS ----------------
def normalize(text):
    return text.lower().strip()

def is_meaningless(msg: str):
    msg = normalize(msg)
    useless = {
        "yes", "no", "ok", "okay", "hmm", "tell me", "continue",
        "hi", "hello", "hey", "hii", "helo", "sup", "yo", "test"
    }
    return msg in useless

# ---------------- FRIENDLY FORMATTER (with conversation history) ----------------
def friendly_reply(info: str, question: str, history: list[dict]) -> str:
    history_text = ""
    if history:
        history_text = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in history[-6:]   # last 3 exchanges
        )

    prompt = f"""You are a campus assistant for SRM Institute of Science and Technology.

Your ONLY job is to rephrase the raw info below into a friendly 1-2 sentence reply.

Raw info (USE ONLY THIS — do not add anything else):
{info}

{"Previous conversation:" + chr(10) + history_text if history_text else ""}

Current question: {question}

STRICT RULES:
- Use ONLY facts from the raw info above
- Do NOT invent names, roles, events, or any details not in raw info
- Do NOT say "I can see that..." or make assumptions about the user
- Use conversation history ONLY to understand follow-up context, not to add facts
- If raw info is insufficient, say exactly: "I only have limited information on that."
- 1-2 sentences max
"""
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            timeout=8
        )
        return response.choices[0].message.content.strip() + " 😊"
    except Exception as e:
        print("LLM ERROR:", e)
        # Groq rate limit / timeout fallback — return raw info directly
        return f"{info} 😊"

# ---------------- LOAD KEY-VALUE TXT FILES ----------------
def load_file(filename):
    data = {}
    path = BASE_DIR / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    key, value = line.split(":", 1)
                    key = normalize(key)
                    value = value.strip()
                    if key and value:
                        data[key] = value
    else:
        log.warning(f"Data file not found: {path}")
    return data

def load_scraped_text(filename):
    path = BASE_DIR / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    log.warning(f"Scraped text not found: {path}")
    return ""

buildings   = load_file("building.txt")
departments = load_file("departments.txt")
tutors      = load_file("tutors.txt")
scraped_text = load_scraped_text("data/website_data.txt")

# ---------------- SMART MATCH ----------------
def smart_lookup(query, data_dict):
    query = normalize(query)

    for key, value in data_dict.items():
        if key in query or query in key:
            return value

    query_words = set(query.split())
    best_match = None
    best_score = 0

    for key, value in data_dict.items():
        score = len(query_words & set(key.split()))
        if score > best_score:
            best_score = score
            best_match = value

    if best_score >= 2:
        return best_match

    match = get_close_matches(query, list(data_dict.keys()), n=1, cutoff=0.6)
    if match:
        return data_dict[match[0]]

    return None

# ---------------- FREE-TEXT SEARCH ON SCRAPED DATA ----------------
def search_scraped_text(query, text, window=600):
    if not text:
        return None

    query_words = set(normalize(query).split())
    stopwords = {"who", "is", "the", "a", "an", "what", "where", "tell", "me", "about", "of", "in", "at"}
    query_words -= stopwords

    if not query_words:
        return None

    chunks = [text[i:i+window] for i in range(0, len(text), window // 2)]
    best_chunk = None
    best_score = 0

    for chunk in chunks:
        chunk_lower = chunk.lower()
        score = sum(1 for word in query_words if word in chunk_lower)
        if score > best_score:
            best_score = score
            best_chunk = chunk

    if best_score >= 2:
        return best_chunk.strip()

    return None

# ---------------- DIRECTION QUERY HANDLER ----------------
DIRECTION_TRIGGERS = [
    "how to reach", "how do i reach", "how to get to", "how do i get to",
    "route to", "route for", "way to", "directions to", "path to",
    "from here", "from tech park", "from ub", "navigate to",
    "where is", "where can i find", "how far is"
]

def is_direction_query(query: str) -> bool:
    q = normalize(query)
    return any(trigger in q for trigger in DIRECTION_TRIGGERS)

def extract_destination(query: str, data_dict: dict) -> tuple[str, str] | None:
    """Find the best-matching destination key from the query."""
    q = normalize(query)
    best_key = None
    best_score = 0
    for key in data_dict:
        # score by how many key words appear in query
        score = sum(1 for word in key.split() if word in q)
        if score > best_score:
            best_score = score
            best_key = key
    if best_key and best_score >= 1:
        return best_key, data_dict[best_key]
    return None

def direction_reply(dest_info: str, query: str, history: list[dict]) -> str:
    prompt = f"""You are a campus assistant for SRM Institute of Science and Technology.

The user is asking for directions or how to reach a location.

Destination info from database:
{dest_info}

Conversation so far:
{chr(10).join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in history[-6:])}

Current question: {query}

RULES:
- Describe WHERE the destination is using ONLY the info above
- Do NOT invent turn-by-turn directions or steps we don't have data for
- If the info mentions what's nearby, use that as a landmark hint
- End with: "For exact directions, ask any security guard or check the campus map at the main gate."
- 2-3 sentences max
"""
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            timeout=8
        )
        return response.choices[0].message.content.strip() + " 😊"
    except Exception as e:
        print("LLM ERROR:", e)
        return f"{dest_info} — For exact directions, ask any security guard or check the campus map at the main gate. 😊"

# ---------------- MAIN AI BRAIN ----------------
def get_answer(query: str, history: list[dict]) -> str:
    if is_meaningless(query):
        return "Hey! Ask me anything about SRM campus — buildings, faculty, departments, facilities, and more. 😊"

    # Check cache first
    cache_key = normalize(query)
    if cache_key in _answer_cache:
        return _answer_cache[cache_key]

    # Expand synonyms in query
    expanded = expand_query(query)

    # Special handling: direction/route queries — look up DESTINATION specifically
    if is_direction_query(query) or is_direction_query(expanded):
        result = extract_destination(expanded, buildings) or extract_destination(query, buildings)
        if result:
            _, dest_info = result
            reply = direction_reply(dest_info, query, history)
            _answer_cache[cache_key] = reply
            return reply

    # Tier 1: Manual curated data
    for dataset in [buildings, departments, tutors]:
        ans = smart_lookup(expanded, dataset)
        if not ans:
            ans = smart_lookup(query, dataset)
        if ans:
            reply = friendly_reply(ans, query, history)
            _answer_cache[cache_key] = reply
            return reply

    # Tier 2: Scraped website text
    ans = search_scraped_text(expanded, scraped_text) or search_scraped_text(query, scraped_text)
    if ans:
        reply = friendly_reply(ans, query, history)
        _answer_cache[cache_key] = reply
        return reply

    # Tier 3: FAISS semantic search
    if db:
        try:
            docs = db.similarity_search(expanded, k=3)
            valid_docs = [d for d in docs if "403 Forbidden" not in d.page_content]
            if valid_docs:
                context = "\n".join(d.page_content for d in valid_docs[:2])
                reply = friendly_reply(context, query, history)
                _answer_cache[cache_key] = reply
                return reply
        except Exception as e:
            log.warning(f"FAISS search failed: {e}")

    # Tier 4: No data — safe hardcoded response (no LLM hallucination)
    return (
        "I don't have that information in my current database. "
        "Please check the official SRM website at srmist.edu.in or contact the department directly. 😊"
    )

# ---------------- ROUTES ----------------
@app.get("/", response_class=HTMLResponse)
def home():
    with open(str(BASE_DIR / "index.html"), "r", encoding="utf-8") as f:
        return f.read()

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    question = data.get("message", "")
    history  = data.get("history", [])     # list of {role, content} dicts
    answer   = get_answer(question, history)
    return {"response": answer}

# ---------------- FEEDBACK ROUTE ----------------
@app.post("/feedback")
async def feedback(request: Request):
    data = await request.json()
    question = data.get("question", "")
    answer   = data.get("answer", "")
    rating   = data.get("rating", "")      # "good" or "bad"

    log_path = str(BASE_DIR / "feedback_log.jsonl")
    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "rating": rating,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    return JSONResponse({"status": "ok"})
