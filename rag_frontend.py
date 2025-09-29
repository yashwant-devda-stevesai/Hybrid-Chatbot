import streamlit as st
from rag_backend import documents_text_chains
import tempfile
import traceback

st.set_page_config(page_title="📚 Hybrid PDF RAG + LLM Chatbot", layout="wide")
st.title("📚 Hybrid Chat with PDFs (RAG + LLM fallback)")

# Sidebar: Previous Questions
st.sidebar.header("🗂 Previous Questions")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "questions" not in st.session_state:
    st.session_state.questions = []

selected_question = st.sidebar.radio("Select a question to view answer", options=st.session_state.questions)

# Upload PDFs
uploaded_files = st.file_uploader("📤 Upload PDF files", type=["pdf"], accept_multiple_files=True)

if uploaded_files and "qa_data" not in st.session_state:
    file_paths, file_names = [], []

    st.markdown("### 📄 Uploaded PDF Details:")
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name
            file_paths.append(tmp_path)
            file_names.append(file.name)
            st.markdown(f"- **{file.name}**")

    st.session_state.qa_data = documents_text_chains(file_paths, file_names)
    st.success("✅ PDFs loaded. Start chatting!")

# Show answer for selected question from sidebar
if selected_question:
    for q, a in st.session_state.chat_history:
        if q == selected_question:
            st.sidebar.markdown(f"**Answer:**\n\n{a}")
            break

# Chat Interface
st.markdown("---")
st.subheader("💬 Ask your question")

with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input("Type your question here...")
    submitted = st.form_submit_button("Ask")

if submitted and user_input and "qa_data" in st.session_state:
    retriever = st.session_state.qa_data["retriever"]
    qa_chain = st.session_state.qa_data["qa_chain"]
    llm = st.session_state.qa_data["llm"]

    try:
        with st.spinner("🤔 Thinking..."):
            # Step 1: Get relevant documents
            docs = retriever.get_relevant_documents(user_input)

            if docs and len(docs) > 0:
                # Step 2: Run QA chain with documents
                answer_result = qa_chain.invoke({
                    "input_documents": docs,
                    "question": user_input
                })

                # Handle result format
                if isinstance(answer_result, dict):
                    answer = answer_result.get("output_text", "").strip()
                else:
                    answer = str(answer_result).strip()

                # If no useful answer, fallback to LLM
                if not answer or answer.lower().startswith("⚠️ answer not found"):
                    llm_resp = llm.invoke(user_input)
                    answer = f"⚠️ Answer not found in documents. Answering from LLM:\n\n{llm_resp.content}"

            else:
                # No documents found → fallback to LLM
                llm_resp = llm.invoke(user_input)
                answer = f"⚠️ No relevant documents found. Answering from LLM:\n\n{llm_resp.content}"

        # Store question and answer
        st.session_state.chat_history.append((user_input, answer))
        if user_input not in st.session_state.questions:
            st.session_state.questions.append(user_input)

    except Exception:
        st.session_state.chat_history.append((user_input, "❗ Internal error occurred."))
        st.error("❌ Something went wrong.")
        st.text(traceback.format_exc())

# Display full chat history
for q, a in st.session_state.chat_history:
    st.markdown(f"🧑 **You:** {q}")
    st.markdown(f"🤖 **Bot:** {a}")
