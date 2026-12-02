# AI PDF Assistant

An AI-powered RAG chatbot that allows users to upload multiple PDF documents and ask questions. It retrieves relevant information from the uploaded PDFs and generates answers using an LLM, along with source file names and page references.

## Features

- Upload multiple PDF documents.
- Extract text from PDF files.
- Split documents into smaller chunks.
- Generate text embeddings using FastEmbed.
- Retrieve relevant chunks using cosine similarity.
- Generate context-based answers using Groq LLM.
- Display source PDF names and page numbers.
- Maintain chat history.
- Handle PDF reading and API errors.

## Tech Stack

- Python
- Streamlit – User interface
- LangChain – Text splitting and LLM prompt chain
- Groq API – Large Language Model
- FastEmbed – Text embeddings
- NumPy – Cosine similarity search
- PyPDF – PDF text extraction
- Python-dotenv – Environment variable management

## How It Works

1. User uploads one or more PDF documents.
2. The application extracts text from the PDFs.
3. Extracted text is divided into smaller chunks.
4. FastEmbed converts chunks into numerical embeddings.
5. NumPy calculates cosine similarity to find relevant chunks.
6. Retrieved chunks are added to the LLM prompt as context.
7. Groq LLM generates an answer based on the provided context.
8. The application displays the answer with source PDF names and page numbers.

## Project Structure

ai-pdf-assistant/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
├── README.md
│
├── data/
│   ├── Python_Basics.pdf
│   └── Python_Advanced_Basics.pdf
│
└── .venv/

## Installation & Setup

1. Clone the repository:

   git clone YOUR_GITHUB_REPOSITORY_URL

2. Open the project folder:

   cd ai-pdf-assistant

3. Create a virtual environment:

   python -m venv .venv

4. Activate the environment (Windows):

   .venv\Scripts\activate

5. Install dependencies:

   pip install -r requirements.txt

6. Create a `.env` file in the project root and add your Groq API key:

   GROQ_API_KEY=your_groq_api_key

7. Run the application:

   python -m streamlit run app.py

## Usage

1. Run the application
2. Upload one or more PDF documents.
3. Wait for text extraction and embeddings generation.
4. Enter your question in the input field.
5. Click **Generate Answer**.
6. View the AI-generated answer and its source references.
7. Review previous conversations in Chat History.