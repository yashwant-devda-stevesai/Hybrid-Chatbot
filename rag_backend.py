from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

def documents_text_chains(file_paths, file_names):
    all_docs = []
    for path, name in zip(file_paths, file_names):
        loader = PyPDFLoader(path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["filename"] = name
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(all_docs)

    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vectorstore = FAISS.from_documents(chunks, embedding_model)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":5})

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    prompt_template = """Use ONLY the following context to answer the question. If the answer is not present, say '⚠️ Answer not found in the documents.'

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    qa_chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)

    return {
        "retriever": retriever,
        "llm": llm,
        "qa_chain": qa_chain,
    }
