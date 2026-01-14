import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# The 3 Adapters we need
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader, YoutubeLoader


load_dotenv()

# --- CONFIGURATION ---
DB_PATH = "./chroma_db_multi"  # New folder for this project
# here ./ means current directory, this path is used as variable to store the vector database, and its creation is handled by Chroma.from_documents()
embedding_function = OpenAIEmbeddings(model="text-embedding-3-small")

# Define your mixed list of sources here
SOURCES = [
    # 1. A PDF (Make sure this file exists in your folder)
    "Attention.pdf",

    # 2. A YouTube Video (e.g., "What is LangChain?")
    "https://youtu.be/bCz4OMemCcA?si=N-aJ40t50-P3NWv1",

    # 3. A Website (e.g., OpenAI's about page)
    "https://research.google/pubs/attention-is-all-you-need/"
]


def load_document(source):
    """
    The Router Function: Detects source type and uses the right loader.
    """
    try:
        if source.endswith(".pdf"):
            print(f"[Loading PDF]: {source}")
            loader = PyPDFLoader(source)
        elif "youtube.com" in source or "youtu.be" in source:
            print(f"[Loading YouTube]: {source}")
            # add_video_info=True gives us title, author, etc. in metadata
            loader = YoutubeLoader.from_youtube_url(source, add_video_info=True)
        elif source.startswith("http"):
            print(f"[Loading Web]: {source}")
            loader = WebBaseLoader(source)
        else:
            print(f"[Error]: Unsupported format -> {source}")
            return []

        return loader.load()
    except Exception as e:
        print(f"[Error] Failed to load {source}: {e}")
        return []


# --- MAIN PIPELINE ---

all_documents = []

# 1. Load All Data
for source in SOURCES:
    docs = load_document(source)
    all_documents.extend(docs)

# extend is used to add multiple documents to the list

print(f"\nTotal Raw Documents Loaded: {len(all_documents)}")

# 2. Chunking (Normalization)
# Critical: We use the same splitter for ALL sources to ensure consistency.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300
)
chunks = text_splitter.split_documents(all_documents)

print(f"Total Chunks Created: {len(chunks)}")

# 3. Store in Vector DB
# Note: We create a NEW database for this multi-source project
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_function,
    persist_directory=DB_PATH
)

print(f"--- Ingestion Complete! Data saved to {DB_PATH} ---")