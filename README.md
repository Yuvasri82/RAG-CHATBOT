# RAG-CHATBOT

# 📄 RAG Document Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets you upload a PDF and ask questions about it. Powered by Groq, FAISS, and Streamlit.

---

## 🚀 Features

- Upload any PDF document
- Ask questions in natural language
- Accurate answers grounded strictly in the document — no hallucinations
- If the answer isn't in the PDF, the bot says so honestly
- Shows page count, word count, and chunk count
- Preview extracted text and chunks

---

## 🛠️ Tech Stack

| Tool | Purpose |

| Streamlit | Frontend UI |
| pypdf | PDF text extraction |
| SentenceTransformers (`all-MiniLM-L6-v2`) | Text embeddings |
| FAISS | Vector similarity search |
| Groq API | LLM for answer generation |
| python-dotenv | Environment variable management |

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/rag-bot.git
cd rag-bot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up environment variables

Create a `.env` file in the root directory:
```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=your_groq_model_name_here
```

> Get your Groq API key at [console.groq.com](https://console.groq.com)
> Run `test.py` to list available Groq models and pick one.

### 4. Run the app
```bash
streamlit run main.py
```

---

## 🧪 Test Groq Connection

To verify your API key and see available models:
```bash
python test.py
```

---

## 📁 Project Structure

```
rag-bot/
├── main.py            # Main Streamlit app
├── test.py            # Groq API connection test
├── requirements.txt   # Python dependencies
├── .env               # API keys (not committed)
└── README.md
```

---

## 💡 How It Works

1. User uploads a PDF
2. Text is extracted and split into overlapping chunks
3. Each chunk is embedded using SentenceTransformers
4. Embeddings are indexed with FAISS
5. On a question, the most relevant chunks are retrieved
6. Groq LLM generates an answer strictly based on those chunks