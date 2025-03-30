# 🚀 **Polcy Q&A**

## 📌 Project Overview
This project integrates advanced AI technologies to extract, process, and analyze policy documents. It leverages PDF extraction, vector databases, and a large language model API for automated question-answer generation.

---

## ✨ Key Features
- 📄 **PDF & Text Extraction**: Extracts text from PDFs using `PyMuPDF`.
- 🔍 **Heading & Context Identification**: Automatically detects section headings and extracts relevant content.
- 📊 **Vector Database Integration**: (Placeholder) Functions for storing and retrieving vector embeddings.
- 🤖 **AI-Powered Q&A Generation**: Uses DeepSeek API to generate intelligent Q&A pairs from policy documents.
- 🔢 **Embeddings with Hugging Face Transformers**: Utilizes `BAAI/bge-m3` for text embeddings.

---

## 🔧 Prerequisites
Ensure the following dependencies are installed before running the project:

### ✅ Step 1: Install Required Packages
```bash
pip install -r requirements.txt
```

### ✅ Step 2: Generate DeepSeek API Key
1. Visit **[DeepSeek API Key Page](https://openrouter.ai/deepseek/deepseek-r1:free/api)**.
2. Copy your API key.
3. Paste it into the `DeepSeekApi` placeholder in the configuration file.

### ✅ Step 3: Install Additional Libraries (If Needed)
```bash
pip install torch transformers pymupdf pandas requests
```

---

## ⚙️ Configuration
Set up your API keys and database connection details before running the script:

```python
DEEPSEEK_API_KEY = "your_deepseek_api_key_here"
FISS_HOST = "localhost"
FISS_PORT = 19530
```

---

## 🚀 Usage Guide
### 📌 1. Extract Text from a PDF
```python
text = extract_text_from_pdf("path/to/file.pdf")
```

### 📌 2. Generate Text Embeddings
```python
embedding = get_embedding("Sample text for embedding")
```

### 📌 3. Search in Vector Database (Placeholder)
```python
search_results = search_fiss("collection_name", "query text")
```

### 📌 4. Generate Q&A Pairs from Policy Documents
```python
qa_pairs = generate_controlled_qa("Heading Title", "Bank Context", "Vendor Context")
```

---

## 🔄 How to Run the Pipeline
Follow these steps to execute the full workflow:

### ✅ Step : Run Pipeline
```bash
python pipeline_config.py
```


## 🔗 API Integration
- 🌐 **DeepSeek API**: Powers intelligent question-answer generation.
- 📥 **Fiss Vector Database (Placeholder)**: Designed for storing and retrieving policy embeddings.

---


