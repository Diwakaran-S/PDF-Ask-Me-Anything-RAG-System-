# 📄 PDF Ask Me Anything (RAG System)

An intelligent PDF question-answering application built with **Streamlit** and **LangChain** using **Retrieval-Augmented Generation (RAG)**. Upload any PDF document and ask questions about its content — the app retrieves relevant sections and generates accurate answers using Google's Gemini AI.

## 🚀 Features

- **PDF Upload** — Upload any PDF document through the web interface
- **Smart Chunking** — Automatically splits documents into meaningful chunks for better retrieval
- **Vector Search** — Uses FAISS vector database for fast semantic similarity search
- **AI-Powered Answers** — Generates context-aware answers using Google Gemini 2.5 Flash
- **Source Transparency** — View the exact document chunks used to generate each answer

## 🏗️ Architecture

```
PDF Upload → Text Extraction → Chunking → Embedding → FAISS Vector Store
                                                            ↓
User Question → Query Embedding → Similarity Search → LLM Answer Generation
```

### RAG Pipeline

1. **Document Loading** — `PyPDFLoader` extracts text from uploaded PDFs
2. **Text Splitting** — `RecursiveCharacterTextSplitter` creates chunks (1000 chars, 200 overlap)
3. **Embedding** — `GoogleGenerativeAIEmbeddings` (gemini-embedding-001) converts text to vectors
4. **Vector Storage** — `FAISS` stores and indexes embeddings for fast retrieval
5. **Retrieval & Generation** — Relevant chunks are retrieved and passed to `Gemini 2.5 Flash` to generate answers

## 📁 Project Structure

```
PDF Ask Me Anything/
├── app.py                  # Streamlit frontend application
├── utils/
│   ├── __init__.py
│   └── rag_pipeline.py     # RAG pipeline (embedding, vectorstore, QA chain)
├── .env                    # Environment variables (API keys)
├── requirements.txt        # Python dependencies
├── vectorstore/            # FAISS index storage (auto-generated)
└── README.md
```

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.8+
- Google Gemini API Key ([Get one free here](https://aistudio.google.com/apikey))

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "9 - PDF Ask Me Anything"
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/Mac
   venv\Scripts\activate           # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**

   Create a `.env` file in the project root:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. Open your browser at `http://localhost:8501`

## 🧑‍💻 Usage

1. **Upload a PDF** — Click "Browse files" or drag and drop a PDF document
2. **Wait for processing** — The app will extract text, create embeddings, and build the vector store
3. **Ask a question** — Type any question about the document in the text input
4. **View the answer** — The AI-generated answer appears below, with expandable source chunks

## 🛠️ Tech Stack

| Component        | Technology                        |
|------------------|-----------------------------------|
| Frontend         | Streamlit                         |
| LLM              | Google Gemini 2.5 Flash           |
| Embeddings       | Google Gemini Embedding 001       |
| Vector Store     | FAISS (Facebook AI Similarity Search) |
| Framework        | LangChain                         |
| PDF Parsing      | PyPDF                             |

## 📦 Dependencies

```
streamlit
langchain
langchain-google-genai
langchain-community
langchain-text-splitters
faiss-cpu
pypdf
python-dotenv
tiktoken
```

## 📝 License

This project is for educational purposes as part of the 30 Day Project Challenge.
