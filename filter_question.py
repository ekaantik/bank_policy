import json
import re
import concurrent.futures
from llm_model import generate_llm_response
from pymilvus import Collection,connections

def extract_json_from_text(response):
    try:
        if isinstance(response, dict):
            return response
        if isinstance(response, list) and len(response) > 0 and isinstance(response[0], dict):
            return response[0]

        match = re.search(r"\{.*\}", response, re.DOTALL)
        if match:
            json_text = match.group(0)
            return json.loads(json_text)

        print(f"⚠️ Warning: No valid JSON found in response. Raw text:\n{response}")
        return None
    except json.JSONDecodeError as e:
        print(f"⚠️ JSON parsing failed. Error: {e}. Raw response:\n{response}")
        return None

def fetch_vendor_policy():

    connections.connect(alias="default", host="192.168.114.213", port="19530")
    collection = Collection("vendor_policies")
    vendor_policies = collection.query(expr="id != ''", output_fields=["full_paragraph"], limit=1000)  # Set a reasonable limit
    return " ".join(policy["full_paragraph"] for policy in vendor_policies if "full_paragraph" in policy)


def extract_keywords_from_policy(policy_text):
    prompt = f'''
    Extract key compliance-related keywords from the following vendor policy:
    """{policy_text}"""

    Provide the output strictly in JSON format:
    {{"keywords": ["keyword1", "keyword2", "keyword3"]}}
    '''
    response = generate_llm_response(prompt)
    extracted_data = extract_json_from_text(response)
    return extracted_data.get("keywords", []) if extracted_data else []

def process_topic(topic, questions, vendor_keywords):
    prompt = f'''
    Filter relevant compliance questions based on vendor policy keywords.
    
    **Output Format**:
    {{"filtered_questions": ["Filtered Question 1", "Filtered Question 2"]}}
    
    **Vendor Keywords**: {', '.join(vendor_keywords)}
    **Generated Questions**: {json.dumps(questions)}
    
    Provide the output strictly in JSON format.
    '''
    
    response = generate_llm_response(prompt)
    filtered_data = extract_json_from_text(response)
    return topic, filtered_data.get("filtered_questions", []) if filtered_data else []

def filter_questions():
    try:
        with open("data/topic_questions.json", "r", encoding="utf-8") as f:
            topic_questions = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"⚠️ Error loading topic questions: {e}")
        return
    
    vendor_policy_text = fetch_vendor_policy()
    if not vendor_policy_text:
        print("⚠️ No vendor policy found. Exiting.")
        return
    
    vendor_keywords = extract_keywords_from_policy(vendor_policy_text)
    if not vendor_keywords:
        print("⚠️ No extracted keywords available. Exiting.")
        return
    
    all_filtered_questions = {}
    
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(process_topic, topic, questions, vendor_keywords): topic for topic, questions in topic_questions.items()}
        for future in concurrent.futures.as_completed(futures):
            try:
                topic, filtered_questions = future.result()
                if filtered_questions:
                    all_filtered_questions[topic] = filtered_questions
            except Exception as e:
                print(f"⚠️ Error processing topic '{futures[future]}': {e}")
    
    output_path_json = "data/filtered_questions.json"
    try:
        with open(output_path_json, "w", encoding="utf-8") as f:
            json.dump(all_filtered_questions, f, indent=4)
        print(f"✅ Filtered questions saved to {output_path_json}")
    except IOError as e:
        print(f"⚠️ Error saving filtered questions: {e}")

if __name__ == "__main__":
    filter_questions()



# import json
# import re
# import concurrent.futures
# from llm_model import generate_llm_response

# def extract_json_from_text(response):
#     try:
#         if isinstance(response, dict):
#             return response
#         if isinstance(response, list) and len(response) > 0 and isinstance(response[0], dict):
#             return response[0]

#         match = re.search(r"\{.*\}", response, re.DOTALL)
#         if match:
#             json_text = match.group(0)
#             return json.loads(json_text)

#         print(f"⚠️ Warning: No valid JSON found in response. Raw text:\n{response}")
#         return None
#     except json.JSONDecodeError as e:
#         print(f"⚠️ JSON parsing failed. Error: {e}. Raw response:\n{response}")
#         return None

# def fetch_vendor_keywords():
#     try:
#         with open("data/vendor_policy.json", "r", encoding="utf-8") as f:
#             vendor_policy = json.load(f)
#     except (FileNotFoundError, json.JSONDecodeError) as e:
#         print(f"⚠️ Error loading vendor policy: {e}")
#         return []
    
#     keywords = set()
#     for policy in vendor_policy:
#         keywords.update(policy.get("keywords", []))
    
#     return list(keywords)  # Remove duplicates

# def keyword_match(question, keywords):
#     return any(keyword.lower() in question.lower() for keyword in keywords)

# def process_topic(topic, questions, vendor_keywords):
#     relevant_questions = [q for q in questions if keyword_match(q, vendor_keywords)]
    
#     if not relevant_questions:
#         return topic, []
    
#     prompt = f'''
#     You are an AI assistant tasked with filtering relevant compliance questions based on vendor policy keywords.
#     Given a set of generated questions and a list of vendor-specific keywords, return only the questions that
#     are relevant to the provided keywords.

#     **Output Format**:
#     {{
#         "filtered_questions": ["Filtered Question 1", "Filtered Question 2"]
#     }}

#     **Vendor Keywords**: {', '.join(vendor_keywords)}
#     **Generated Questions**: {json.dumps(relevant_questions)}

#     Provide the output strictly in JSON format.
#     '''
    
#     response = generate_llm_response(prompt)
#     filtered_data = extract_json_from_text(response)
    
#     return topic, filtered_data.get("filtered_questions", []) if filtered_data else []

# def filter_questions():
#     try:
#         with open("data/topic_questions.json", "r", encoding="utf-8") as f:
#             topic_questions = json.load(f)
#     except (FileNotFoundError, json.JSONDecodeError) as e:
#         print(f"⚠️ Error loading topic questions: {e}")
#         return
    
#     vendor_keywords = fetch_vendor_keywords()
#     if not vendor_keywords:
#         print("⚠️ No vendor keywords available. Exiting.")
#         return
    
#     all_filtered_questions = {}
    
#     with concurrent.futures.ThreadPoolExecutor() as executor:
#         futures = {executor.submit(process_topic, topic, questions, vendor_keywords): topic for topic, questions in topic_questions.items()}
#         for future in concurrent.futures.as_completed(futures):
#             try:
#                 topic, filtered_questions = future.result()
#                 if filtered_questions:
#                     all_filtered_questions[topic] = filtered_questions
#             except Exception as e:
#                 print(f"⚠️ Error processing topic '{futures[future]}': {e}")
    
#     output_path_json = "data/filtered_questions.json"
#     try:
#         with open(output_path_json, "w", encoding="utf-8") as f:
#             json.dump(all_filtered_questions, f, indent=4)
#         print(f"✅ Filtered questions saved to {output_path_json}")
#     except IOError as e:
#         print(f"⚠️ Error saving filtered questions: {e}")

# if __name__ == "__main__":
#     filter_questions()
