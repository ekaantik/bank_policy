import json
import os
import docx  
import tiktoken  
from llm_model import generate_llm_response

tokenizer = tiktoken.get_encoding("cl100k_base")

def count_tokens(text):
    """Counts tokens in a given text."""
    return len(tokenizer.encode(text))

def extract_text_from_docx(docx_path):
    """Extracts text from a Word (.docx) file while ensuring no words or sentences are lost."""
    doc = docx.Document(docx_path)
    text = []
    current_paragraph = []

    for para in doc.paragraphs:
        para_text = para.text.strip()

        if para_text:  # Process only non-empty lines
            current_paragraph.append(para_text)

            # If it ends with a punctuation, treat it as a complete paragraph
            if para_text[-1] in ".!?":
                text.append(" ".join(current_paragraph))
                current_paragraph = []  # Reset buffer

    # Capture any remaining text in buffer (if last paragraph didn't end with punctuation)
    if current_paragraph:
        text.append(" ".join(current_paragraph))

    return text  # Ensures all words from the document are included

def extract_json_from_text(response):
    """Attempts to extract and correct JSON content from LLM response safely."""
    if isinstance(response, dict):  
        return response

    if isinstance(response, list) and len(response) > 0 and isinstance(response[0], dict):
        return response[0]  

    if isinstance(response, str):  
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            json_text = response[start:end]

            # Try to parse JSON
            parsed_json = json.loads(json_text)
            return parsed_json

        except json.JSONDecodeError:
            print("⚠️ LLM response is not valid JSON. Converting to JSON format.")

            # Attempt to format response as JSON instead of skipping
            fixed_json = {"error": "Invalid JSON", "raw_response": response}
            return fixed_json  # Return raw response instead of skipping

    print("⚠️ Unexpected response format from LLM. Returning raw text.")
    return {"error": "Unexpected format", "raw_response": response}

def extract_bank_policy(file_path):
    """Processes a bank policy document (DOCX), extracts structured data without losing words or sentences."""
    if file_path.endswith(".docx"):
        chunks = extract_text_from_docx(file_path)
    else:
        raise ValueError("⚠️ Unsupported file format. Use .docx only")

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
                print(f"⚠️ Chunk {idx + 1} contained invalid JSON. Logging raw response.")
                structured_data.append({"error": "Invalid JSON", "chunk_index": idx + 1, "raw_text": chunk})  # Store raw text instead of skipping

    output_path = "data/bank_policy.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(structured_data, f, indent=4)

    print(f"✅ Bank policy successfully extracted and saved to {output_path}")

if __name__ == "__main__":
    file_path = "data/bank_policy.docx"  # Change as needed
    extract_bank_policy(file_path)
