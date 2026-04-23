import os
from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_and_split_documents(data_dir="documents"):
    """
    Loads all PDFs from the specified directory and splits them into chunks.
    """
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Created directory: {data_dir}. Please place your PDFs here.")
        return []

    # Using DirectoryLoader to load all PDFs in the folder
    loader = DirectoryLoader(data_dir, glob="**/*.pdf", loader_cls=PyMuPDFLoader)
    documents = loader.load()
    
    if not documents:
        print("No PDF documents found in the directory.")
        return []
        
    print(f"Loaded {len(documents)} document pages.")

    # Split documents into smaller, semantically meaningful chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")
    
    return chunks

def load_and_split_single_document(file_path):
    """
    Loads a single PDF and splits it into chunks.
    """
    loader = PyMuPDFLoader(file_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)

def extract_text_from_pdf(file_path):
    """
    Extracts raw text from a single PDF. Useful for JD parsing.
    """
    loader = PyMuPDFLoader(file_path)
    documents = loader.load()
    return "\n".join([doc.page_content for doc in documents])

if __name__ == "__main__":
    # Test the loader
    chunks = load_and_split_documents()
