import os
from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings   # fixed: was langchain_community
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).parent.resolve()   # absolute path — works on Pi regardless of CWD
DATA_PATH = BASE_DIR / "data"
DB_PATH   = str(BASE_DIR / "faiss_db")

documents = []

for file in os.listdir(DATA_PATH):
    path = str(DATA_PATH / file)

    if file.endswith(".txt"):
        try:
            loader = TextLoader(path, encoding="utf-8")
            documents.extend(loader.load())
            print(f"  Loaded: {file}")
        except Exception as e:
            print(f"  Skipped {file}: {e}")

    elif file.endswith(".pdf"):
        try:
            loader = PyPDFLoader(path)
            documents.extend(loader.load())
            print(f"  Loaded: {file}")
        except Exception as e:
            print(f"  Skipped {file}: {e}")

if not documents:
    print("No documents found in data/. Add .txt or .pdf files first.")
    exit(1)

print(f"\nLoaded {len(documents)} document(s). Splitting...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
docs = text_splitter.split_documents(documents)
print(f"Split into {len(docs)} chunks.")

print("Building embeddings (this may take a few minutes on Pi)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = FAISS.from_documents(docs, embeddings)
db.save_local(DB_PATH)

print(f"\nFAISS database saved to: {DB_PATH}")
print("Done!")
