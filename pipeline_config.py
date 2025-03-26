import os
import re
import json
import requests
import torch
import fitz  # PyMuPDF for PDF extraction
import pandas as pd
from transformers import AutoModel, AutoTokenizer

# =======================================
# Configuration and Global Variables
# =======================================
# DeepSeek API configuration
DEEPSEEK_API_KEY = "your_deepseek_api_key_here"  # Replace with your DeepSeek API key
DEEPSEEK_API_URL = "https://openrouter.ai/api/v1/chat/completions"  # DeepSeek API endpoint

# Fiss Vector DB configuration (placeholder)
FISS_HOST = "localhost"
FISS_PORT = 19530  # Change as needed
FISS_COLLECTION_BANK = "bank_policies"
FISS_COLLECTION_VENDOR = "vendor_policies"

# HuggingFace model for embeddings
MODEL_NAME = "BAAI/bge-m3"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

# =======================================
# Utility Functions for Embeddings
# =======================================
def get_embedding(text):
    """
    Convert text into embeddings using the specified transformer model.
    """
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        embeddings = model(**inputs).last_hidden_state.mean(dim=1)
    return embeddings.numpy().tolist()

# =======================================
# Fiss Vector DB Integration (Placeholder)
# =======================================
def connect_to_fiss():
    """
    Connect to the Fiss vector database.
    Replace this placeholder with your actual connection code.
    """
    print(f"Connecting to Fiss at {FISS_HOST}:{FISS_PORT} ...")
    # TODO: Initialize and return your Fiss DB client/connection
    return None

def search_fiss(collection, query, top_k=3):
    """
    Search the Fiss vector DB collection.
    Replace the placeholder code with your actual query API calls.
    """
    query_embedding = get_embedding(query)
    # TODO: Load the Fiss collection and perform a vector search using query_embedding.
    # For now, we simulate the result as an empty list.
    print(f"Searching collection '{collection}' for query: {query}")
    results = []  # Replace with actual search results from Fiss
    # Expecting each result to be a dict with at least a key "full_paragraph"
    return [r.get("full_paragraph") for r in results if r.get("full_paragraph")]

def generate_answer(query, collection, collection_name):
    """
    Retrieve documents from the Fiss vector DB collection and generate an answer using DeepSeek.
    """
    retrieved_docs = search_fiss(collection, query)
    retrieved_docs = [doc for doc in retrieved_docs if isinstance(doc, str)]
    
    if not retrieved_docs:
        return "Not found", "Not found"
    
    context = "\n".join(retrieved_docs)
    reference = retrieved_docs[0].split(". ")[0] if retrieved_docs else "Not found"
    
    prompt = f"""
Please answer the following question based only on the given context. Do not generate or infer any information beyond what is provided.

Context from {collection_name}:
{context}

Question: {query}

If an exact answer is found in the context, return it in JSON format:
{{"answer": "Exact answer from the context."}}

If the answer is not found in the context, return:
{{"answer": "Not included in the provided context."}}
    """
    # Use DeepSeek API call below as the LLM response generator
    response_text = call_deepseek_api(prompt, max_tokens=500)
    try:
        response = json.loads(response_text)
    except Exception:
        print("⚠️ DeepSeek response is not valid JSON. Using raw text fallback.")
        response = {"answer": response_text if isinstance(response_text, str) else "Not found"}
    
    return response["answer"], reference

# =======================================
# PDF/Text Extraction and Headings Extraction
# =======================================
def extract_text_from_pdf(file_path):
    """
    Extracts and returns all text from a PDF file using PyMuPDF.
    """
    doc = fitz.open(file_path)
    text = "\n".join(page.get_text() for page in doc)
    return text

def read_text_file(file_path):
    """
    Reads and returns text from a plain text file.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def extract_headings(text):
    """
    Extracts headings from text using a regex pattern.
    Only includes headings starting with "1", "2", or "3".
    """
    pattern = r'^\s*(\d+(?:\.\d+)*)(?:\s+|-)(.+)$'
    headings = []
    for match in re.finditer(pattern, text, re.MULTILINE):
        number = match.group(1).strip()
        title = match.group(2).strip()
        if number.startswith(("1", "2", "3")):
            headings.append({
                "number": number,
                "title": title,
                "full_heading": f"{number} {title}"
            })
    return headings

def get_paragraphs_for_heading(text, heading):
    """
    Extracts paragraphs that belong to a given heading.
    Captures text starting at the heading and stops at the next numbered heading.
    """
    lines = text.splitlines()
    context_lines = []
    capture = False
    heading_pattern = r'^\s*\d+(?:\.\d+)*'  # New numbered headings
    for line in lines:
        if not capture:
            if heading.lower() in line.lower():
                capture = True
                context_lines.append(line.strip())
        else:
            # Stop when a new heading is encountered that does not contain the current heading text
            if re.match(heading_pattern, line) and heading.lower() not in line.lower():
                break
            context_lines.append(line.strip())
    return "\n".join(context_lines)

def find_vendor_context(text, heading):
    """
    Attempts to extract relevant context from the vendor policy by searching for paragraphs
    that contain significant words from the heading.
    Returns up to the first three matching paragraphs.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    heading_clean = re.sub(r"[^\w\s]", "", heading.lower())
    words = [w for w in heading_clean.split() if len(w) > 2]
    matched = [p for p in paragraphs if any(word in p.lower() for word in words)]
    return "\n\n".join(matched[:3])

# =======================================
# DeepSeek API Call Function
# =======================================
def call_deepseek_api(prompt, max_tokens=800):
    """
    Sends a prompt to the DeepSeek API with controlled parameters.
    Adjust parameters (temperature, top_p, etc.) as needed.
    """
    headers = {
        'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
        'Content-Type': 'application/json'
    }
    data = {
        "model": "deepseek/deepseek-chat:free",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
        "frequency_penalty": 0.8,
        "presence_penalty": 1.2,
        "stop": ["END"],
        "user": "user12345"
    }
    response = requests.post(DEEPSEEK_API_URL, headers=headers, json=data)
    try:
        res_json = response.json()
    except Exception as e:
        print("Failed to decode JSON response:", e)
        print("Response text:", response.text)
        return "Error: Unable to decode API response."
    if 'choices' in res_json:
        return res_json['choices'][0]['message']['content']
    else:
        print("API response missing 'choices' key. Full response:")
        print(json.dumps(res_json, indent=4))
        return "Error: API response did not contain choices."

# =======================================
# Controlled Q&A Generation Using DeepSeek
# =======================================
def generate_controlled_qa(heading, bank_context, vendor_context):
    """
    Constructs a prompt to generate exactly 5 Q&A pairs in JSON format.
    Each pair contains:
      - 'question' (shared),
      - 'bank_answer' (from bank policy context),
      - 'vendor_answer' (from vendor policy context).
    """
    prompt = (
        f"Using the following policy section heading and its contexts, generate exactly 5 Q&A pairs in valid JSON format as a list of objects. "
        f"Each object must include the keys 'question', 'bank_answer', and 'vendor_answer'. The 'question' must be identical, while 'bank_answer' "
        f"should be derived from the Bank Policy Context and 'vendor_answer' from the Vendor Policy Context.\n\n"
        f"Heading: {heading}\n\n"
        f"Bank Policy Context (first 500 chars): {bank_context[:500]}...\n\n"
        f"Vendor Policy Context (first 500 chars): {vendor_context[:500]}...\n\n"
        f"Return only the JSON array, for example:\n"
        f"[{{\"question\": \"<question>\", \"bank_answer\": \"<bank answer>\", \"vendor_answer\": \"<vendor answer>\"}}, ...]"
    )
    qa_response = call_deepseek_api(prompt, max_tokens=800)
    try:
        qa_json = json.loads(qa_response)
    except Exception as e:
        print("JSON parsing failed for heading:", heading)
        print("Raw output:", qa_response)
        qa_json = qa_response  # Fallback to raw text if JSON parsing fails
    return qa_json

# =======================================
# Process Headings for Q&A Comparison
# =======================================
def process_headings_for_comparison(bank_file, vendor_file):
    """
    Extract headings from the bank policy, retrieve corresponding contexts from both bank and vendor policies,
    then generate controlled Q&A pairs for each heading.
    Returns a list of result dictionaries.
    """
    bank_text = extract_text_from_pdf(bank_file)
    vendor_text = read_text_file(vendor_file)
    
    headings = extract_headings(bank_text)
    print(f"Found {len(headings)} headings in bank policy.")
    results = []
    
    for heading in headings:
        heading_text = heading["full_heading"]
        print(f"\nProcessing heading: {heading_text}")
        
        bank_context = get_paragraphs_for_heading(bank_text, heading_text)
        vendor_context = find_vendor_context(vendor_text, heading_text)
        
        if not bank_context:
            print("Skipping heading (no bank context found):", heading_text)
            continue
        
        qa_pairs = generate_controlled_qa(heading_text, bank_context, vendor_context)
        
        result = {
            "heading": heading_text,
            "bank_context": bank_context[:300] + "..." if len(bank_context) > 300 else bank_context,
            "vendor_context": vendor_context[:300] + "..." if len(vendor_context) > 300 else vendor_context,
            "qa_pairs": qa_pairs
        }
        results.append(result)
    return results

# =======================================
# Save Results to JSON and Excel
# =======================================
def save_results(results, json_filename="controlled_heading_qna.json", excel_filename="controlled_heading_qna.xlsx"):
    with open(json_filename, "w", encoding="utf-8") as f_json:
        json.dump(results, f_json, indent=4, ensure_ascii=False)
    # For Excel, we flatten the data; here we just store heading and raw Q&A pairs as string.
    excel_data = []
    for res in results:
        excel_data.append({
            "Heading": res["heading"],
            "Bank Context": res["bank_context"],
            "Vendor Context": res["vendor_context"],
            "Q&A Pairs": json.dumps(res["qa_pairs"], ensure_ascii=False)
        })
    df = pd.DataFrame(excel_data)
    df.to_excel(excel_filename, index=False)
    print(f"Results saved to {json_filename} and {excel_filename}")

# =======================================
# Main Execution Function
# =======================================
def main():
    # Connect to Fiss vector database (placeholder)
    fiss_client = connect_to_fiss()
    
    # File paths for policies – adjust these paths as needed.
    bank_policy_file = "bank_policy.pdf"      # Bank policy PDF
    vendor_policy_file = "vendor_policy.txt"  # Vendor policy text file
    
    # Optionally, you might use the vector DB retrieval functions (generate_answer) here for Q&A on specific queries.
    # For example:
    # query = "What are the data encryption standards?"
    # bank_answer, ref_bank = generate_answer(query, FISS_COLLECTION_BANK, "Bank Policies")
    # vendor_answer, ref_vendor = generate_answer(query, FISS_COLLECTION_VENDOR, "Vendor Policies")
    # print("Bank answer:", bank_answer)
    # print("Vendor answer:", vendor_answer)
    
    # Process headings and generate controlled Q&A pairs using DeepSeek API.
    results = process_headings_for_comparison(bank_policy_file, vendor_policy_file)
    save_results(results)
    
    if results:
        sample = results[0]
        print("\nSample Result:")
        print("Heading:", sample["heading"])
        print("Bank Q&A (first 200 chars):", str(sample["qa_pairs"])[:200] + "...")
    else:
        print("No results generated.")

if __name__ == "__main__":
    main()
