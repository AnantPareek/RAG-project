import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from vector_store import get_vector_store

load_dotenv()

def build_rag_chain():
    """
    Constructs the core Retrieval-Augmented Generation chain.
    """
    # 1. Initialize the Vector Store Retriever
    db = get_vector_store()
    retriever = db.as_retriever(search_kwargs={"k": 3}) # Get top 3 most relevant chunks
    
    # 2. Initialize the Gemini LLM
    # We use gemini-pro (or gemini-1.5-pro/flash) for text generation
    api_key = os.getenv("GEMINI_API_KEY")
    os.environ["GOOGLE_API_KEY"] = api_key
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        temperature=0.3, # Low temperature for more factual, less creative responses
        convert_system_message_to_human=True,
        google_api_key=api_key
    )
    
    system_prompt = (
        "You are an expert Application Tracking System (ATS) and Senior Technical Recruiter. "
        "Your task is to review the provided resume context and evaluate the candidate. "
        "If a Job Description (JD) is provided, compare the resume against the JD, highlighting missing keywords from the JD and giving a match score out of 100 based on how well the resume fits the JD. "
        "If no JD is provided, give an overall ATS match score out of 100 based on standard industry expectations. "
        "Highlight strong points, missing keywords, and suggest areas for improvement. "
        "Be specific, professional, and objective. Do not hallucinate skills not present in the text.\n\n"
        "Restrict your answers to 200 words.\n\n"
        "Job Description:\n{jd_text}\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])
    
    # 4. Chain it all together
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

def answer_question(query: str):
    chain = build_rag_chain()
    response = chain.invoke({"input": query})
    return response["answer"]

if __name__ == "__main__":
    # Simple CLI test
    query = "What is the primary topic of the documents provided?"
    print(f"Query: {query}")
    answer = answer_question(query)
    print(f"\nAnswer:\n{answer}")
