import json
import fitz  
import os
import tiktoken  
from llm_model import generate_llm_response

tokenizer = tiktoken.get_encoding("cl100k_base")

def count_tokens(text):
    """Counts tokens in a given text."""
    return len(tokenizer.encode(text))

def chunk_text(text, max_tokens=3000):
    """Splits text into chunks while respecting token limits."""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0

    for word in words:
        word_length = count_tokens(word)
        if current_length + word_length > max_tokens:
            chunks.append(" ".join(current_chunk))
            current_chunk = [word]
            current_length = word_length
        else:
            current_chunk.append(word)
            current_length += word_length

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file."""
    doc = fitz.open(pdf_path)
    text = "\n".join(page.get_text("text") for page in doc)
    return text

def extract_json_from_text(response):
    """Extracts JSON content from LLM response safely."""
    if isinstance(response, dict):  
        return response

    if isinstance(response, list) and len(response) > 0 and isinstance(response[0], dict):
        return response[0]  
    if isinstance(response, str):  
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            json_text = response[start:end]
            return json.loads(json_text)
        except json.JSONDecodeError:
            print("⚠️ Warning: LLM response is not valid JSON. Returning raw text.")
            return {"error": "Invalid JSON", "raw_response": response}

    print("⚠️ Unexpected response format from LLM. Returning raw text.")
    return {"error": "Unexpected format", "raw_response": response}

def extract_bank_policy(file_path):
    """Processes a bank policy document (PDF or TXT), splits it into chunks, and extracts structured data."""
    if file_path.endswith(".pdf"):
        policy_text = extract_text_from_pdf(file_path)
    elif file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            policy_text = f.read()
    else:
        raise ValueError("⚠️ Unsupported file format. Use .txt or .pdf")

    chunks = chunk_text(policy_text, max_tokens=3000)
    structured_data = []

    for idx, chunk in enumerate(chunks):
        print(f"🔹 Processing chunk {idx + 1}/{len(chunks)}...")

        prompt = f"""
        You are an AI expert in document analysis. Extract structured topics from the following bank policy document. 
        Return **ONLY** valid JSON without additional text.
        
        ### Input Policy Text:
        {chunk}

        ### Expected JSON Format:
        ```json
        {{
            "topics": [
                {{
                    "topic_name": "Concise section title",
                    "full_paragraph": "The complete text of this section from the document.",
                    "summary": "A brief 2-3 sentence summary highlighting key points.",
                    "keywords": ["keyword1", "keyword2", "keyword3"]
                }}
            ]
        }}
        ```

        ### Extraction Guidelines:
        - **"topic_name"**: Generate a meaningful title summarizing the section.  
        - **"full_paragraph"**: Extract the entire section text verbatim.  
        - **"summary"**: Provide a short 2-3 sentence summary of the section.  
        - **"keywords"**: Identify 3-5 key terms relevant to the section’s content.  

        ### Important Rules:
        - **Return only JSON. No explanations or extra text.**  
        - **Ensure valid JSON format.**  
        - **Extract only from the provided text (do not hallucinate).**  
        """

        response = generate_llm_response(prompt)

        if response:
            json_data = extract_json_from_text(response)
            if json_data and "topics" in json_data:
                structured_data.extend(json_data["topics"])
            else:
                print(f"⚠️ Chunk {idx + 1} did not contain valid JSON. Skipping.")

    output_path = "data/vendor_policy.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(structured_data, f, indent=4)

    print(f"✅ Bank policy successfully extracted and saved to {output_path}")

if __name__ == "__main__":
    file_path = "data\\vendor_policy.pdf"  #change for bank and vendor policy both for extract both
    extract_bank_policy(file_path)