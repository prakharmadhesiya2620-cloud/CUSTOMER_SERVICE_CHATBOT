# 📊 AI Customer Operations Hub & Sentiment Tracker

A high-performance, privacy-first local RAG (Retrieval-Augmented Generation) application that ingests customer support datasets, conducts vector-based semantic searches, detects user emotional states, and updates real-time analytics KPI dashboards. 

Powered entirely on your local hardware using **Ollama** and **LangChain** to guarantee 100% data compliance, zero API costs, and unlimited requests.

---

## 🚀 Key Features

* **Real-Time KPI Tracking:** Dynamic Streamlit counters instantly log and map positive, neutral, and escalated negative customer interactions.
* **Local Semantic Search Engine:** Custom vector index generation using **FAISS** and **HuggingFace Embeddings** (`all-MiniLM-L6-v2`) to query your private underlying context data (`dataset.csv`).
* **Advanced Sentiment Classification:** Layered structured prompting forces the model to parse customer inputs into explicit `[SENTIMENT DETECTED]`, `[EMOTION CHARACTERIZATION]`, and empathetic `[BOT ANSWER]` nodes.
* **State Rotation Shield:** Safe Session State memory loops prevent network-induced automatic page refreshes from inflating metrics dashboard cards.

---

## 🛠️ Architecture & Tech Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit | Responsive multi-column analytics console & chat portal |
| **Orchestration** | LangChain | Manages `RetrievalQA` pipeline and customized prompt structures |
| **Vector Database** | FAISS | High-speed local indices for contextual document search |
| **Embeddings Model** | HuggingFace Transformers | Transforms raw text into dense, mathematical vector chunks |
| **Inference Engine** | Ollama (`llama3.2` / `llama3`) | Low-latency local LLM hosting tool running directly on host RAM/GPU |

---

## 📂 Project Directory Structure

```text
CUSTOMER_SERVICE_CHATBOT/
│
├── dataset/
│   └── dataset.csv          # Customer support Q&A knowledge base dataset
│
├── faiss_index/             # Local vector database files (generated at runtime)
│   ├── index.faiss
│   └── index.pkl
│
├── src/                     # Core application source scripts
│   ├── langchain_helper.py  # LangChain pipeline configurations & LLM integration
│   └── main.py              # Streamlit dashboard layout & session metrics UI
│
├── .gitignore               # Instructs Git to ignore system caches, keys, and local indexes
├── README.md                # Project documentation and setup instructions
└── requirements.txt         # Manifest tracking locked framework dependencies