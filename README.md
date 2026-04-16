# Policy Compliance & Document Alignment System

An AI-powered compliance intelligence system that compares client policy documents against vendor policies to determine regulatory alignment, identify obligation gaps, and generate structured compliance reports.

This system combines:
- Semantic embeddings (SentenceTransformers)
- LLM-based legal reasoning (Mistral via Langchain)
- Domain-based paragraph classification
- Atomic obligation analysis
- Gap detection & remediation suggestions

---

## Project Overview

Organizations often need to assess whether vendor policies satisfy internal internal regulatory and compliance requirements.

Manual review is:
- Time-consuming
- Subjective
- Inconsistent
- Difficult to scale

This system automates:
1. Policy Ingestion
2. Paragraph classification 
3. Atomic obligation extraction
4. Semantic comparison
5. Match Classification (Full/Partial/Weak/Unmatched)
6. Gap analysis
7. Remediation suggestion generation
8. Structured compliance reporting

---

## Core Architecture

### 1. Document Ingestion:
- Policy Documents are split into paragraphs
- Paragraphs are stored in the database
- Domain classification is applied
- Further broken into atomic obligations

**Modules:**
```bash
app/ingestion/
  paragraph_splitter.py
  atomic_splitter.py
```

### 2. Domain Classification:
Each paragraph is classified into a regulatory domain such as:
- Compliance & Regulatory Obligations
- Information Security
- Governance
- Risk Management
- Enforcement

**Modules:**
```bash
app/classification/
  domain_classifier.py
  atomic_classifier.py
  prompts.py
```

### 3. Vector Search (Embedding Layer):
- Vendor paragraphs are embedded using:
```bash
all-mpnet-base-v2
```
- Domain-aware vector search retrieves top candidates
  
**Module:**
```bash
app/comparison/vector_store.py
```

### 4. AI-Based Semantic Matching:
The system evaluates whether a vendor paragraph substantially satisfies a client obligation.

**Evaluation Criteria:**
- Equivalent scope
- Equivalent regulatory refrence
- Equivalent inplementation obligation
- Equivalent enforcement requirement

**LLM Used:**
- mistral-small-latest
- Deterministic (temperature=0)
- Strict JSON response format

**Module:**
```bash
app/comparison/semantic_matcher.py
```

### 5. Atomic-Level Matching:
Client paragraphs are decomposed into atomic obligations to ensure precise gap detection. Client clauses are split into atomic obligations and classified into:
- Fully Matched (≥ 0.75)
- Partially Matched (≥ 0.60)
- Weakly Matched (≥ 0.50)
- Unmatched (<0.50 or no AI result)

This improves granularity and accuracy of compliance analysis.

**Module:**
```bash
app/comparison/atomic_matcher.py
```

### 6. Gap Analysis:
Each atomic obligation is:
- Compared with top vendor candidates
- Evaluated using AI similarity score
- Categorized into match levels
- Missing obligations flagged as gaps

**Module:**
```bash
app/comparison/gap_analyzer.py
```

### 7. Remediation Engine:
Automatically generates suggested vendor language to close identified gaps.

**Module:**
```bash
app/comparison/remediation.py
```

### 8. Report Builder:
Produces structured JSON output:
- Fully Matched obligations
- Partially Matched Obligations
- Weak Matched Obligations
- Unmatched obligations
- Confidence scores
- Gap explanations
- Suggested remediation text

**Module:**
```bash
app/comparison/report_builder.py
```

## System Folw

```bash
Client Document
        ↓
Paragraph Split
        ↓
Atomic Obligation Extraction
        ↓
Domain Classification
        ↓
Vendor Vector Search
        ↓
AI Semantic Matching
        ↓
Match Classification (Full / Partial / Weak / None)
        ↓
Gap Detection
        ↓
Remediation Suggestions
        ↓
Structured Compliance Report
```


## Output Example
```bash
{
    "matched": {
        "fully_matched": [
            {
                "client_atomic": "Comply with all applicable regulation and legislation, internal policies and contractual obligations",
                "gap_type": "FULL MATCH",
                "reason": "Both clauses share the same intent (compliance with regulations and laws) but the vendor clause is more specific about 'law of the land' and 'locations related to operations and information processing', while the client clause is broader with 'internal policies and contractual obligations'.",
                "suggested_vendor_text": "We are committed to ensuring compliance with all applicable regulation and legislation, internal policies and contractual obligations, including the Confidentiality, Integrity, and Availability (CIA) of its information assets against the consequences of confidentiality breaches, failures of integrity and/or interruptions to their availability. To provide adequate protection to information assets, we have built the Information Security Management System (ISMS) which includes the respective policies to be followed in a diligent, consistent, and impartial manner. We have implemented procedures and controls at all levels to protect the confidentiality and integrity of information stored and processed on our systems and ensure that information is available only to authorized persons as and when required.",
                "closest_vendor_text": "We are committed to comply with all applicable regulations and law of the land in all locations related to our operations and information processing",
                "closest_embedding_score": 0.637,
                "ai_similarity_score": 0.85
            }
        ],
        "partially_matched": [
            {
                "client_atomic": "The Company Policies are reviewed periodically by our Management Team to ensure its effectiveness and consistency with the evolving changes of legislation within our scope of work and consistency in the quality of services we deliver to our client",
                "gap_type": "PARTIAL MATCH",
                "reason": "Both clauses emphasize periodic reviews and assessments, but the Client clause focuses on company policies in general and their alignment with legislation and service quality, while the Vendor clause specifically targets Information Security policy and compliance team activities.",
                "suggested_vendor_text": "We are committed to ensuring the Confidentiality, Integrity, and Availability (CIA) of the Company Policies and providing comprehensive protection to its information assets against the consequences of confidentiality breaches, failures of integrity and/or interruptions to their availability. To provide adequate protection to information assets, we have built the Information Security Management System (ISMS) which includes the respective policies to be followed in a diligent, consistent, and impartial manner. We have implemented procedures and controls at all levels to protect the confidentiality and integrity of information stored and processed on our systems and ensure that information is available only to authorized persons as and when required. We will review the Company Policies periodically to ensure their effectiveness and consistency with the evolving changes of legislation within our scope of work and consistency in the quality of services we deliver to our client.",
                "closest_vendor_text": "Our compliance team ensures regular and continuous monitoring by conducting periodic assessments, reviews, and audits of our Information Security policy",
                "closest_embedding_score": 0.561,
                "ai_similarity_score": 0.6
            }
        ],
        "weak_matched": []
    },
    "unmatched_client_paragraphs": [
        {
            "client_atomic": "DIAB Engineering is committed to providing a safe and healthy work environment for all employees, contractors, visitors and 3rd party personnel",
            "gap_type": "NO MATCH",
            "reason": "Both clauses relate to access control and safety in a work environment, but the client clause focuses on general safety and health commitments, while the vendor clause specifies access principles to production data for support and troubleshooting. The intent is somewhat related but lacks alignment in detail and scope.",
            "suggested_vendor_text": "We are committed to ensuring the Confidentiality, Integrity, and Availability (CIA) of client information and providing comprehensive protection to its information assets against the consequences of confidentiality breaches, failures of integrity and/or interruptions to their availability. To provide adequate protection to client information assets, we have built the Information Security Management System (ISMS) which includes the respective policies to be followed in a diligent, consistent, and impartial manner. We have implemented procedures and controls at all levels to protect the confidentiality and integrity of client information stored and processed on our systems and ensure that information is available only to authorized persons as and when required.",
            "closest_vendor_text": "We follow as needed basis access principles to production data to only a select few of these workforces who need such access to provide support and troubleshooting",
            "closest_embedding_score": 0.476,
            "ai_similarity_score": 0.3
        },
        
        {
            "client_atomic": "Polices are reinforced during Company Induction presentations and In-House Training Programs",
            "gap_type": "NO MATCH",
            "reason": "Both clauses relate to security training, but the client clause specifies reinforcement during induction and in-house training, while the vendor clause mentions a quick reference guide. The intent is similar (security awareness), but the details and methods differ significantly.",
            "suggested_vendor_text": "We reinforce policies during Company Induction presentations and In-House Training Programs.",
            "closest_vendor_text": "Further, We have identified various types of behaviours that contribute to building security culture in an organisation",
            "closest_embedding_score": 0.51,
            "ai_similarity_score": 0.3
        },
        {
            "client_atomic": "The Company Policies shown in Appendix ‘A’ have been issued by the Group Risk Manager",
            "gap_type": "NO MATCH",
            "reason": "Both clauses relate to policies and risk management, but the Client clause is specific to Company Policies issued by the Group Risk Manager, while the Vendor clause is broader, mentioning policies, processes, objectives, and procedures for risk and information security management without referencing a specific authority.",
            "suggested_vendor_text": "The Company Policies shown in Appendix ‘A’ have been issued by the Group Risk Manager and are implemented within our Information Security Management System (ISMS), which includes the respective policies to be followed in a diligent, consistent, and impartial manner. We are committed to ensuring the Confidentiality, Integrity, and Availability (CIA) of information assets and providing comprehensive protection against the consequences of confidentiality breaches, failures of integrity, and/or interruptions to their availability. We have implemented procedures and controls at all levels to protect the confidentiality and integrity of information stored and processed on our systems and ensure that information is available only to authorized persons as and when required.",
            "closest_vendor_text": "We have established policies, related processes, objectives, and procedures relevant for managing risks and improving information security to deliver results in accordance with our overall policies and objectives",
            "closest_embedding_score": 0.53,
            "ai_similarity_score": 0.3
        }
    ],
    "document_summary": {
        "total_client_paragraphs": 5,
        "fully_matched": 1,
        "partially_matched": 1,
        "weak_matched": 0,
        "matched_count": 2,
        "coverage_percentage": 40.0,
        "average_confidence": 0.73
    }
}
```

---

## Tech Stack
- Python 3.11.9
- FastAPI
- SQLAlchemy
- SentenceTransformers
- LangChain
- Mistral AI
- PostgreSQL
- Custome domain-aware vector store

---

## Installation

### 1. Clone Repository
```bash
git clone https://github.com/Vishwa-Bhalodiya/PolicyAlign/tree/main
cd policy-compliance-system
```

### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Environment Variables
Create **.env** file:
```bash
DB_USER=your_user
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=5432
DB_NAME=your_database_name
MISTRAL_API_KEY=your_api_key
```

### 5. Run Application
```bash
uvicorn app.main:app --reload
```

### 6. Test APIs using Postman
Once the server is running(uvicorn app.main:app --reload), you can test the APIs using Postman.

  #### 1. Upload Document API
  **Endpoint:**
  ```bash
  POST http://localhost:8000/api/upload/upload-policy/?document_type=vendor/client
  ```
  **Body (form-data):**
  - **file:** Upload your PDF or text document

  **Response:**
  ```bash
  {
      "file_id": "de5cd54c-634b-42da-ae31-9f14a4aca804",
      "filename": "Policy2Example.pdf",
      "message": "File uploaded. Processing started."
  }
  ```

  #### 2. Compare Documents API
  **Endpoint:**
  ```bash
  GET http://localhost:8000/api/document-matching/?client_document_id=1&vendor_document_id=2
  ```
  
---

## Key Features
- Domain-aware semantic matching
- AI-based substantial satisfaction evaluation
- Atomic obligation detection
- Multi-level match classification (Full/Partial/Weak)
- Gap identification
- Remediation suggestion generation
- Structured compliance reporting
- Confidence scoring
- Deterministic AI output

---

## Matching Logic Philosophy
This system does NOT rely only on embedding similarity.

Final classification is based on:

- AI similarity score
- Semantic understanding
- Obligation completeness

### Thresholds:
| Type       | Score  |
| ---------- | ------ |
| Full Match | ≥ 0.75 |
| Partial    | ≥ 0.60 |
| Weak       | ≥ 0.50 |
| Unmatched  | < 0.50 |


---

## Compliance Philosophy
This system is designed to be:
- Conservative
- Defensible
- Audit-friendly
- Legally structured

It prioritized explicit obligation equivalence over vague governance language.

---

## Future Enhancement
- Partial Satisfaction category
- Risk scoring engine
- Multi-document batch comparison
- UI dashboard
- Compliance heatmap visualization
- Continuous improvement detection engine
- Role-based access control
- Enterprise logging & monitoring

---


 
