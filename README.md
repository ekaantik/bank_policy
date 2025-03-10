# Bank Policy vs Client Policy Checker

## 1️⃣ Project Overview
This project is designed to **compare bank policies with client policies** using **AI-powered Retrieval-Augmented Generation (RAG)** techniques. It automates policy comparison by:

✅ Extracting **key questions** from the bank's policy using AI  
✅ Storing **bank and client policies** in a **FAISS vector database**  
✅ Retrieving **relevant answers** from both policies using **vector search & AI**  
✅ **Comparing answers** using semantic similarity scoring  
✅ Generating a **detailed report** in **Excel (`.xlsx`)** and **JSON (`.json`)**  

This solution helps **banks** and **clients** identify policy mismatches quickly and efficiently.

---

## 2️⃣ Step-by-Step Implementation

### **Step 1: Setup the Project Environment**
#### 🔹 Clone the Repository
```bash
git clone https://github.com/ekaantik/bank_policy.git
cd bank_policy
```

#### 🔹 Create and Activate a Virtual Environment
```bash
python -m venv policychecker
source policychecker/bin/activate   # Mac/Linux
policychecker\Scripts\activate    # Windows
```

#### 🔹 Install Required Dependencies
```bash
pip install -r requirements.txt
```

#### 🔹 Set GROQ API Key as an Environment Variable
If using **Groq AI models**, set the API key:
```bash
$env:GROQ_API_KEY="your_groq_api_key_here"  # Windows (PowerShell)
export GROQ_API_KEY='your_groq_api_key_here'  # Mac/Linux
```

---

### **Step 2: Store Policies in Vector Database**
- **Bank and Client policies** are stored in a **FAISS vector database** for efficient retrieval.
- This step allows quick lookup of relevant sections for policy comparison.

---

### **Step 3: Extract Keywords from Bank Policies**
- Keywords are extracted from the **bank's policy documents** to identify important topics.
- This helps in filtering relevant questions.

---

### **Step 4: Generate Key Questions from Bank Policies**
- The system uses an **LLM (Large Language Model)** to generate questions from the **bank’s policy**.
- These questions act as a benchmark to compare against the **client's policy**.

---

### **Step 5: Retrieve Answers from Both Policies**
- Answers are retrieved using **vector search (FAISS)** combined with an **AI model**.
- The system finds the most relevant sections in both the **bank's** and **client's** policies.
- The **retrieved answers** are then processed using an **LLM** for better understanding.

---

### **Step 6: Compare Answers & Compute Similarity**
- The system compares **bank policy answers** with **client policy answers**.
- It calculates a **similarity score** to determine how closely the two policies align.

---

### **Step 7: Generate Final Reports**
- Results are saved in **two formats**:
  - 📊 **Excel Report (`comparison_results.xlsx`)**
  - 📜 **JSON Report (`comparison_results.json`)**

---

### **Step 8: Run the Complete Pipeline**
```bash
python main.py
```

This will execute the entire workflow, from policy storage to report generation.

---

## 3️⃣ Additional Notes

### 🔹 Changing the AI Model (If Needed)
If you hit token limits or need a different model, update `answer_comparator.py`:
```python
from langchain_groq import ChatGroq
self.answer_model = ChatGroq(model_name="llama3-8b-8192", temperature=0)
```

### 🔹 Optimizing Performance
- Reduce **FAISS search depth** (`top_k=3` instead of `5`) in `vector_store.py`.
- Use **batch processing** to speed up answer retrieval in `answer_comparator.py`.

---

## 🎯 Conclusion
This system **automates policy comparison** using **AI & vector search**. It provides an efficient way to analyze **policy mismatches** between banks and clients.

For any issues or contributions, refer to the **GitHub repository** and documentation.

