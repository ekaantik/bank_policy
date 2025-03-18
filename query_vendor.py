import json
import os
import torch
from pymilvus import connections, Collection
from llm_model import generate_llm_response
from transformers import AutoModel, AutoTokenizer

connections.connect("default", host="localhost", port="19530")

bank_policies = Collection("bank_policies")
vendor_policies = Collection("vendor_policies")

model_name = "BAAI/bge-m3"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def get_embedding(text):
    """ Convert text into embeddings """
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        embeddings = model(**inputs).last_hidden_state.mean(dim=1)
    return embeddings.numpy().tolist()

def retrieve_docs(collection, query, top_k=3):
    """ Search Milvus collection """
    query_embedding = get_embedding(query)
    collection.load()
    
    results = collection.search(
        query_embedding,
        "embedding",
        param={"metric_type": "L2"},
        limit=top_k,
        output_fields=["full_paragraph"]
    )

    return [hit.entity.get("full_paragraph") for hit in results[0] if hit.entity.get("full_paragraph")]

def generate_answer(query, collection, collection_name):
    """ Generate answer with LLM """
    retrieved_docs = retrieve_docs(collection, query)
    retrieved_docs = [doc for doc in retrieved_docs if isinstance(doc, str)]

    if not retrieved_docs:
        return "Not found"

    context = "\n".join(retrieved_docs)

    prompt = f"""
    Please answer the following question based on the given context:
    
    Context from {collection_name}:
    {context}

    Question: {query}

    Provide a concise and easy-to-understand summary in JSON format:
    {{"answer": "Summarized response here, ensuring clarity and accuracy."}}
"""

    # prompt = f"""
    # Please answer the following question based on the given context:
    
    # Context from {collection_name}:
    # {context}

    # Question: {query}

    # Respond in JSON format: {{"answer": "your response here"}}
    # """
    
    response = generate_llm_response(prompt)

    if isinstance(response, dict) and "answer" in response:
        return response["answer"]
    else:
        print("⚠️ LLM did not return valid JSON. Using raw text fallback.")
        return response if isinstance(response, str) else "Not found"

def check_compliance(answer_bank, answer_vendor):
    """ Compare two answers for compliance """
    if answer_bank == "Not found" or answer_vendor == "Not found":
        return "Not enough data"

    prompt = f"""
    Compare the following two responses:

    Bank Policies Answer: {answer_bank}
    Vendor Policies Answer: {answer_vendor}

    If both are aligned, return "Compliant".
    If not aligned, return "Non-Compliant".
    """
    compliance_result = generate_llm_response(prompt)
    return compliance_result if isinstance(compliance_result, str) else "Not enough data"

def process_questions(file_path):
    """ Load Questions and Process Answers """
    with open(file_path, "r") as file:
        questions_data = json.load(file)

    results = {}

    for topic, questions in questions_data.items():
        results[topic] = []
        for question in questions:
            answer_bank = generate_answer(question, bank_policies, "Bank Policies")
            answer_vendor = generate_answer(question, vendor_policies, "Vendor Policies")
            compliance = check_compliance(answer_bank, answer_vendor)

            results[topic].append({
                "question": question,
                "answer_from_bank": answer_bank,
                "answer_from_vendor": answer_vendor,
                "compliance_status": compliance
            })

    with open("answers_compliance_testing.json", "w") as outfile:
        json.dump(results, outfile, indent=4)
    print("✅ Answers saved in answers_compliance.json")

process_questions("data\\topic_questions.json")
