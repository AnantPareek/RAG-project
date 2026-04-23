import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from data_loader import load_and_split_documents, load_and_split_single_document

# Load environment variables (like API keys)
load_dotenv()

CHROMA_PATH = "chroma_db"

def get_vector_store():
    """
    Initializes or retrieves the Chroma vector store with Gemini embeddings.
    If documents exist and the DB is empty, it populates it.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("Please set your GEMINI_API_KEY in the .env file")

    os.environ["GOOGLE_API_KEY"] = api_key

    # Use Google's Gemini Embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
    
    # Check if the database folder already exists
    if os.path.exists(CHROMA_PATH) and len(os.listdir(CHROMA_PATH)) > 0:
        print("Loading existing vector database...")
        db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    else:
        print("No existing database found. Creating a new one...")
        chunks = load_and_split_documents()
        if not chunks:
            print("No documents found to embed. Vector store will be empty.")
            # Initialize empty store
            db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
        else:
            print(f"Embedding and storing {len(chunks)} chunks in ChromaDB...")
            db = Chroma.from_documents(
                chunks, 
                embeddings, 
                persist_directory=CHROMA_PATH
            )
            print("Vector database created and saved.")
            
    return db

def add_document_to_store(file_path):
    """
    Chunks a single document and adds it to the Chroma vector store.
    """
    db = get_vector_store()
    chunks = load_and_split_single_document(file_path)
    if chunks:
        print(f"Adding {len(chunks)} chunks from {file_path} to ChromaDB...")
        db.add_documents(chunks)
        print("Document added successfully.")
        return True
    return False

if __name__ == "__main__":
    db = get_vector_store()
