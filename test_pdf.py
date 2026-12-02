from dotenv import load_dotenv
import os

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

print("API Key Loaded:", groq_api_key is not None)

from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    temperature=0
)

print("Groq LLM connected!")
import numpy as np
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/Python_Basics.pdf")

pages = loader.load()

print("Total Pages:", len(pages))
print(pages[0].page_content[:500])

print(type(pages[0]))
print(pages[0].metadata)

from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(pages)

print("Total Chunks:", len(chunks))
print("\nFirst Chunk:")
print(chunks[0].page_content)
print(chunks[0].metadata)

from fastembed import TextEmbedding

embedding_model = TextEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

print("Embedding model loaded!")
texts = [chunk.page_content for chunk in chunks]

vectors = list(embedding_model.embed(texts))

print("Total Embeddings:", len(vectors))
print("First Embedding:", vectors[0][:5])

vectors_array = np.array(vectors)

print("Vectors Shape:", vectors_array.shape)

question = "Who created Python?"

question_vector = list(
    embedding_model.embed([question])
)[0]

print("Question Vector Shape:", question_vector.shape)

similarities = np.dot(vectors_array, question_vector) / (
    np.linalg.norm(vectors_array, axis=1) *
    np.linalg.norm(question_vector)
)

print("Similarity Scores:", similarities)
threshold = 0.80

if np.max(similarities) < threshold:
    print("No relevant information found in PDF.")
    exit()
top_3_indices = np.argsort(similarities)[-3:][::-1]

top_3_chunks = [chunks[i] for i in top_3_indices]

context = "\n\n".join(
    chunk.page_content for chunk in top_3_chunks
)

print("Top 3 Relevant Chunks:")
print(context)

from langchain_core.prompts import ChatPromptTemplate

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

response = chain.invoke({
    "context": context,
    "question": question
})

print("AI Answer:")
print(response.content)