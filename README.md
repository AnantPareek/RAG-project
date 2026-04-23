# Intelligent Resume ATS & Document Automation (RAG)

An end-to-end Retrieval-Augmented Generation (RAG) pipeline designed to act as an automated Application Tracking System (ATS) and Technical Recruiter. This system evaluates resumes against Job Descriptions (JDs), extracts keywords, and provides actionable feedback using LangChain, Google's Gemini API, and ChromaDB.

## 🚀 Features

- **Dynamic Document Processing:** Upload Resume PDFs and extract text dynamically using robust parsers (`PyMuPDF`).
- **Targeted ATS Evaluation:** Optionally upload a Job Description (JD) to evaluate your resume specifically against the role's requirements.
- **RAG Architecture:** Leverages LangChain to chunk document text and store vector embeddings locally using ChromaDB for highly contextual semantic search.
- **Interactive UI:** A clean, two-column interface built with Gradio for seamless drag-and-drop user interaction.
- **Expert Recruiter Persona:** Powered by Google's Gemini 2.5 Flash API, precisely prompt-engineered to evaluate fit scores and prevent AI hallucinations.

## 🛠️ Technology Stack

- **Backend:** Python
- **LLM / AI:** LangChain, Google Gemini API
- **Vector Database:** ChromaDB
- **Document Parsers:** PyMuPDF, PyPDF
- **Frontend UI:** Gradio

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YourUsername/RAG-project.git
   cd RAG-project
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables:**
   - Create a `.env` file in the root directory (you can copy `.env.example`).
   - Add your Google Gemini API key:
     ```env
     GEMINI_API_KEY="your_api_key_here"
     ```

## 💻 Usage

1. Start the Gradio application:
   ```bash
   python app.py
   ```
2. Open the provided local URL in your browser (usually `http://127.0.0.1:7860`).
3. Upload your **Resume PDF** in the first slot and click **Process Resume**.
4. *(Optional)* Upload a **Job Description PDF** in the second slot and click **Process JD**.
5. Ask the chatbot questions like:
   - *"What is my ATS score?"*
   - *"What keywords am I missing for this JD?"*

## 📁 Project Structure

- `app.py`: The main Gradio UI and frontend routing logic.
- `rag_chain.py`: Contains the LangChain pipeline, Gemini configuration, and the ATS system prompt.
- `data_loader.py`: Handles loading PDFs and splitting them into readable chunks.
- `vector_store.py`: Manages vector embeddings and the local ChromaDB database.

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.
