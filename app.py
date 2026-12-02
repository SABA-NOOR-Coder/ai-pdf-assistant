import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import TextEmbedding
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("Groq API key not found! Please check your .env file.")
    st.stop()
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    temperature=0
)
st.success("Groq LLM connected successfully!")

prompt = ChatPromptTemplate.from_template("""
Answer the question using only the provided context.

If the answer is not present in the context, say:
"I could not find the answer in the provided PDF."

Context:
{context}

Question:
{question}
""")
chain = prompt | llm
@st.cache_resource
def load_embedding_model():
    return TextEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

@st.cache_data
def create_embeddings(texts):
    embedding_model = load_embedding_model()
    return list(embedding_model.embed(texts))

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.markdown("""
<style>
div.stButton > button {
    background-color: black;
    color: white;
    border: 1px solid black;
    border-radius: 8px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #333333;
    color: white;
    border-color: #333333;
}
</style>
""", unsafe_allow_html=True)

st.title("📚 AI PDF Assistant")

st.markdown(
    "### Chat with your documents using AI"
)

st.caption(
    "Upload multiple PDFs and get intelligent answers "
    "with relevant source references."
)

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"{len(uploaded_files)} PDF(s) uploaded successfully!")

    with st.sidebar:
        st.title("📚 Uploaded Documents")

        for uploaded_file in uploaded_files:
            st.write("📄", uploaded_file.name)

    pages = []

    for uploaded_file in uploaded_files:
        st.write("📄", uploaded_file.name)

        try:
            pdf_reader = PdfReader(uploaded_file)

            for page_number, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text() or ""

                pages.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "page": page_number,
                            "source": uploaded_file.name
                        }
                    )
                )

        except Exception as e:
            st.error(f"Could not read {uploaded_file.name}: {e}")
            st.stop()


    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(pages)

    if not chunks:
        st.error("No readable text found in these PDFs.")
        st.stop()

    st.write("Total Chunks:", len(chunks))

    texts = [chunk.page_content for chunk in chunks]

    vectors = create_embeddings(texts)

    st.write("Embeddings generated successfully!")
    st.write("Total Embeddings:", len(vectors))

    question = st.text_input(
        "Ask your question",
        placeholder="e.g. What is inheritance in Python?"
)

    if st.button("🤖 Generate Answer", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question.")
            st.stop()
        question_vector = create_embeddings([question])[0]
        

        import numpy as np

        vectors_array = np.array(vectors)

        similarities = np.dot(
            vectors_array, question_vector
        ) / (
            np.linalg.norm(vectors_array, axis=1)
            * np.linalg.norm(question_vector)
        )

        top_3_indices = np.argsort(similarities)[-3:][::-1]

        top_3_chunks = [chunks[i] for i in top_3_indices]

        context = "\n\n".join(
            chunk.page_content for chunk in top_3_chunks
        )

       
        sources = sorted(set(
            (
                chunks[i].metadata["source"],
                chunks[i].metadata["page"] + 1
            )
            for i in top_3_indices
        ))

    

        with st.expander("View Retrieved Sources"):
            st.write(context)

        try:
            with st.spinner("AI is thinking..."):
                response = chain.invoke({
                    "context": context,
                    "question": question
             })

        except Exception as e:
            st.error(f"AI response failed: {e}")
            st.stop()

        st.subheader("AI Answer")
        st.write(response.content)

        st.subheader("📚 Sources")

        for filename, page_number in sources:
            st.caption(
                f"📄 {filename} — Page {page_number}"
            )

        st.session_state.chat_history.append({
            "question": question,
            "answer": response.content
        })



st.subheader("Chat History")

for chat in st.session_state.chat_history:

    with st.chat_message("user"):
        st.write(chat["question"])

    with st.chat_message("assistant"):
        st.write(chat["answer"])


if st.button("Clear Chat", key="clear_chat"):
    st.session_state.chat_history = []
    st.rerun()
