# main.py

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import tempfile
import os

from rag_backend import documents_text_chains  # your existing chain function
from pydantic import BaseModel

app = FastAPI()

# Allow frontend (e.g., Streamlit, React) to communicate
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global session state (simulates memory)
session = {
    "qa_chain": None,
    "file_names": [],
    "file_paths": []
}


@app.post("/upload/")
async def upload_files(files: List[UploadFile] = File(...)):
    file_paths = []
    file_names = []

    for file in files:
        suffix = os.path.splitext(file.filename)[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            file_path = tmp.name
            file_paths.append(file_path)
            file_names.append(file.filename)

    # Build chain and store in session
    qa_chain = documents_text_chains(file_paths, file_names)
    session["qa_chain"] = qa_chain
    session["file_paths"] = file_paths
    session["file_names"] = file_names

    return {
        "message": f"Successfully processed {len(files)} files.",
        "file_names": file_names
    }


class QuestionInput(BaseModel):
    question: str


@app.post("/ask/")
async def ask_question(payload: QuestionInput):
    qa_chain = session.get("qa_chain")

    if not qa_chain:
        return {"error": "No documents uploaded yet. Please upload PDFs first."}

    try:
        result = qa_chain.invoke({"question": payload.question})
        return {
            "question": payload.question,
            "answer": result.get("answer", "No answer returned.")
        }
    except Exception as e:
        return {
            "error": str(e)
        }


@app.get("/")
def root():
    return {"message": "PDF RAG Chatbot API is running."}
