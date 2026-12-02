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

- User uploads one or more PDF documents.
- The application extracts text from the PDFs.
- Extracted text is divided into smaller chunks.
- FastEmbed converts chunks into numerical embeddings.
- NumPy calculates cosine similarity to find relevant chunks.
- Retrieved chunks are added to the LLM prompt as context.
- Groq LLM generates an answer based on the provided context.
- The application displays the answer with source PDF names and page numbers.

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

- Clone the repository:

   git clone YOUR_GITHUB_REPOSITORY_URL

- Open the project folder:

   cd ai-pdf-assistant

- Create a virtual environment:

   python -m venv .venv

- Activate the environment (Windows):

   .venv\Scripts\activate

- Install dependencies:

   pip install -r requirements.txt

- Create a `.env` file in the project root and add your Groq API key:

   GROQ_API_KEY=your_groq_api_key

- Run the application:

   python -m streamlit run app.py

## Usage

- Run the application
- Upload one or more PDF documents.
- Wait for text extraction and embeddings generation.
- Enter your question in the input field.
- Click **Generate Answer**.
- View the AI-generated answer and its source references.
- Review previous conversations in Chat History.