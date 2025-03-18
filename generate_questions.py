import json
import re
from llm_model import generate_llm_response  

def extract_json_from_text(response):
    """
    Extracts and validates JSON from LLM response using regex to handle extra text.
    Returns the parsed JSON object if valid, otherwise returns None.
    """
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

def generate_questions():
    """
    Generates all possible verification questions for each policy topic.
    Saves the results to a JSON file.
    """
    with open("data/bank_policy.json", "r", encoding="utf-8") as f:
        bank_policies = json.load(f)

    topic_questions = {}  

    for topic in bank_policies:
        prompt = f"""
        You are a compliance AI tasked with generating verification questions for vendor policies based on the provided bank policy topic and summary. Your response must strictly adhere to the following guidelines:

        1. **Output Format**: Your response must be in valid JSON format with no extra text outside the JSON object. Do not include any explanations, notes, or additional text.
        2. **JSON Structure**: The JSON object must contain a single key "questions" with an array of strings as its value. Each string in the array should be a clear, concise, and relevant verification question.
        3. **Question Quality**: Ensure each question is specific to the policy topic and summary provided. Avoid generic or vague questions.
        4. **Number of Questions**: Generate between 3 to 5 questions per topic, depending on the complexity and scope of the policy.

        Here is the required JSON format:
        {{
            "questions": [
                "Question 1?",
                "Question 2?",
                "Question 3?"
            ]
        }}

        **Bank Policy Topic**: {topic['topic_name']}
        **Summary**: "{topic['summary']}"

        **Example Output**:
        {{
            "questions": [
                "Does the vendor comply with the bank's data encryption standards?",
                "Has the vendor undergone a third-party security audit in the past year?",
                "Does the vendor have a documented incident response plan?"
            ]
        }}

        Now, generate the verification questions for the provided policy topic and summary.
        """

        response = generate_llm_response(prompt)

        question_data = extract_json_from_text(response)

        if question_data and "questions" in question_data and isinstance(question_data["questions"], list):
            topic_questions[topic["topic_name"]] = question_data["questions"]
        else:
            print(f"⚠️ Skipping invalid response for topic: {topic['topic_name']}")
            print(f"🔍 Raw response:\n{response}")

    output_path = "data/topic_questions.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(topic_questions, f, indent=4)

    print(f"✅ All possible questions generated and saved to {output_path}")

if __name__ == "__main__":
    generate_questions()