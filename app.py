import os
import gradio as gr
from rag_chain import build_rag_chain
from vector_store import add_document_to_store
from data_loader import extract_text_from_pdf

# Initialize the chain once when the app starts
try:
    print("Initializing RAG pipeline...")
    rag_chain = build_rag_chain()
    print("Pipeline ready.")
except Exception as e:
    rag_chain = None
    print(f"Failed to initialize pipeline: {e}")

def process_uploaded_resume(file):
    if not file:
        return "Please upload a valid PDF file."
    
    try:
        filepath = file.name if hasattr(file, 'name') else file
        success = add_document_to_store(filepath)
        
        if success:
            return f"Successfully processed '{os.path.basename(filepath)}'. You can now ask for your ATS score!"
        else:
            return "Failed to process document."
    except Exception as e:
        return f"Error adding document: {str(e)}"

def process_uploaded_jd(file):
    if not file:
        return "No JD provided.", ""
    try:
        filepath = file.name if hasattr(file, 'name') else file
        text = extract_text_from_pdf(filepath)
        return f"Successfully processed JD '{os.path.basename(filepath)}'.", text
    except Exception as e:
        return f"Error processing JD: {str(e)}", ""

def chat_function(message, history, jd_text):
    if not rag_chain:
        return "System error: RAG pipeline not initialized. Did you set your GEMINI_API_KEY?"
    
    jd_content = jd_text if jd_text.strip() else "None Provided."
    
    try:
        response = rag_chain.invoke({"input": message, "jd_text": jd_content})
        return response["answer"]
    except Exception as e:
        return f"Error computing response: {str(e)}"

# Create the Gradio web interface with a custom Blocks layout
with gr.Blocks(title="Resume ATS Scorer") as demo:
    gr.Markdown("# 📄 Resume ATS Scorer")
    gr.Markdown("Upload your resume and optionally a Job Description (JD). Ask for an ATS match score, missing keywords, and recruiter feedback.")
    
    jd_state = gr.State("")
    
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="1. Upload Resume (PDF)")
            upload_btn = gr.Button("Process Resume")
            upload_status = gr.Textbox(label="Resume Status")
            
            gr.Markdown("---")
            
            jd_input = gr.File(label="2. Optional: Upload Job Description (PDF)")
            jd_btn = gr.Button("Process JD")
            jd_status = gr.Textbox(label="JD Status")
            
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=600)
            msg = gr.Textbox(label="Ask about your resume (e.g., 'What is my ATS score?')")
            clear = gr.Button("Clear Chat")
            
    # Link the file upload button
    upload_btn.click(
        fn=process_uploaded_resume,
        inputs=[file_input],
        outputs=[upload_status]
    )
    
    # Link the JD upload button
    jd_btn.click(
        fn=process_uploaded_jd,
        inputs=[jd_input],
        outputs=[jd_status, jd_state]
    )
    
    # Link the chat submission
    def respond(user_message, chat_history, current_jd):
        bot_message = chat_function(user_message, chat_history, current_jd)
        chat_history.append((user_message, bot_message))
        return "", chat_history

    msg.submit(respond, [msg, chatbot, jd_state], [msg, chatbot])
    clear.click(lambda: ("", []), inputs=None, outputs=[msg, chatbot], queue=False)

if __name__ == "__main__":
    demo.launch()
