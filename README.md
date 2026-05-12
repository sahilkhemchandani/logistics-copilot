# 🚢 Logistics Copilot — RAG-Based Freight Operations AI

> Ask natural language questions over 10,000+ freight records.
> No SQL. No Excel. Just plain English.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangChain](https://img.shields.io/badge/LangChain-Latest-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorDB-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Live-red)

## 📌 What It Does

Natural language Q&A over synthetic freight and logistics data including:
- SLA breach analysis across 200 customers
- Route performance comparison across 35 origin-destination pairs
- Billing error detection and anomaly flagging
- Carrier performance benchmarking
- Container ground rent tracking

## 🏗️ Architecture
User Query → Embedding → ChromaDB Semantic Search →
LangChain Context Builder → Llama 3.3 70B → Cited Answer

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Vector Database | ChromaDB |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| LLM | Llama 3.3 70B via Groq API |
| Orchestration | LangChain |
| Frontend | Streamlit |
| Dataset | 10,000 synthetic freight records |

## 🚀 Quick Start

```bash
git clone https://github.com/sahilkhemchandani/logistics-copilot
cd logistics-copilot
pip install -r requirements.txt
cp .env.example .env        # Add your Groq API key
python data/generate_data.py
python scripts/ingest.py
streamlit run app/main.py
```

## 💬 Sample Queries

- "Which customers have the highest SLA breach rate?"
- "What is the most common reason for delays?"
- "Show all shipments with billing errors"
- "Compare carrier performance across all routes"
- "Average container dwell time by destination port"

## 📊 Dataset

Synthetic dataset modelled on real Indian freight operations:
- 10,000 shipment records covering 2024 to 2025
- 200 customers, 7 origins, 5 destination ports
- 5 carriers, 3 container types
- Around 18% SLA breach rate, 5% billing error rate

## 📁 Project Structure
logistics-copilot/
├── app/
│   ├── main.py            # Streamlit frontend
│   ├── rag_pipeline.py    # End-to-end RAG chain
│   ├── embedder.py        # ChromaDB retrieval
│   ├── llm_client.py      # Groq API wrapper
│   └── prompts.py         # System and RAG prompts
├── data/
│   └── generate_data.py   # Synthetic dataset generator
├── scripts/
│   ├── ingest.py          # Embed and load into ChromaDB
│   └── evaluate.py        # RAG evaluation suite
├── .env.example
├── requirements.txt
└── README.md

---
Built by Sahil Khemchandani |
[LinkedIn](https://linkedin.com/in/sahilkhemchandani)