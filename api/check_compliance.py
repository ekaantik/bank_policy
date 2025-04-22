import json
from groq_model import run_completion
from embed_policy import embed_policy_text
from pymilvus import Collection, connections
import numpy as np

def search_milvus(collection_name, query_embedding, top_k=1):
    """Search Milvus for most relevant paragraph based on embedding."""
    collection = Collection(name=collection_name)
    search_params = {"metric_type": "L2", "params": {"nprobe": 10}}

    results = collection.search(
        data=[query_embedding],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        output_fields=["topic_name", "full_paragraph"]
    )
    hits = results[0]
    if hits:
        return hits[0].entity.get("full_paragraph")
    return ""

def check_compliance_with_milvus():
    # Load question set
    with open("bank_questions.json") as f:
        questions = json.load(f)

    # Connect to Milvus
    connections.connect(alias="default", host="localhost", port="19530")

    results = {}

    for topic, question_list in questions.items():
        results[topic] = []

        for question in question_list:
            # Generate embedding for the question
            embedding = embed_policy_text([question])[0]

            # Retrieve most relevant policy paragraphs from both bank & vendor collections
            bank_paragraph = search_milvus("bank_policy", embedding)
            vendor_paragraph = search_milvus("vendor_policy", embedding)

            # Build LLM prompt
            prompt = f"""
You are a Compliance Auditor.

Bank Policy: {bank_paragraph}

Vendor Policy: {vendor_paragraph}

Question: {question}

Evaluate whether the vendor is compliant with the bank’s policy. Return a JSON:
{{
  "question": "{question}",
  "answer_from_bank": "...",
  "answer_from_vendor": "...",
  "compliance_status": "Compliant/Non-Compliant/Partially Compliant",
  "reference_bank": "...",
  "reference_vendor": "..."
}}
            """

            # Run completion
            response = run_completion(prompt)
            try:
                parsed = json.loads(response)
                results[topic].append(parsed)
            except json.JSONDecodeError:
                print(f"⚠️ Failed to parse response for: {question}")
                results[topic].append({
                    "question": question,
                    "error": "Invalid JSON response from LLM."
                })

    with open("compliance_results_milvus.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    check_compliance_with_milvus()
