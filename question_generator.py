import os
import re
import json
import tiktoken  # Tokenizer to accurately count tokens
from langchain_groq import ChatGroq

class QuestionGenerator:
    def __init__(self):
        """Initialize the model for generating questions."""
        self.model = ChatGroq(model_name="mixtral-8x7b-32768", temperature=0)
        self.output_folder = "output"
        os.makedirs(self.output_folder, exist_ok=True)  # Ensure output folder exists
        self.tokenizer = tiktoken.get_encoding("cl100k_base")  # OpenAI tokenizer
        self.max_tokens = 2000  # Buffer to stay within token limits

    def generate_questions(self, policies):
        """
        Generates questions separately for each document and saves them in a formatted JSON file.
        """
        formatted_output = {}  # Store results for each document

        for filename, text in policies.items():
            chunks = self.chunk_text(text, self.max_tokens)
            all_questions = set()  # Store unique questions

            for i, chunk in enumerate(chunks):
                prompt = f"""
                Generate a concise list of 5-10 key questions a client might ask about this policy:

                {chunk}

                Only return the questions in a numbered list. No explanations.
                """

                try:
                    response = self.model.invoke(prompt)
                    if isinstance(response, list) and response and hasattr(response[0], "content"):
                        questions = response[0].content.split("\n")
                    elif hasattr(response, "content"):
                        questions = response.content.split("\n")
                    else:
                        raise ValueError(f"Unexpected API response format: {response}")

                    questions = [q.strip() for q in questions if q.strip()]
                    all_questions.update(questions)
                except Exception as e:
                    print(f"Error processing chunk {i+1} in {filename}: {e}")

            # Ensure extracted questions are stored properly
            formatted_output[filename] = {
                "questions": sorted(list(all_questions)) if all_questions else []
            }

        # Save formatted questions
        questions_file = os.path.join(self.output_folder, "questions.json")
        with open(questions_file, "w", encoding="utf-8") as f:
            json.dump(formatted_output, f, indent=4)

        return formatted_output

    def filter_relevant_questions(self, questions, bank_keywords, client_policy_text):
        """
        Filters questions based on keyword relevance to both bank and client policies.
        """
        if not isinstance(questions, dict):
            raise ValueError(f"Expected a dictionary format for 'questions', but received {type(questions)}.")

        relevant_output = {}

        # ✅ Step 1: Extract **only** the keywords from the bank policy that exist in the client policy
        client_keywords = set(re.findall(r"\b\w+\b", client_policy_text.lower()))
        matched_keywords = {kw for kw in bank_keywords if kw.lower() in client_keywords}

        if not matched_keywords:
            print("⚠️ No matching keywords found between bank policy and client policy!")

        for filename, question_data in questions.items():
            if not isinstance(question_data, dict) or "questions" not in question_data:
                print(f"Skipping {filename}: Missing 'questions' key.")
                continue  # Skip invalid data

            relevant_questions = set()

            # ✅ Step 2: Select only questions that contain the **matched keywords**
            for question in question_data["questions"]:
                question_lower = question.lower()
                if any(keyword in question_lower for keyword in matched_keywords):
                    relevant_questions.add(question)

            relevant_output[filename] = {
                "relevant_questions": sorted(list(relevant_questions))
            }

        # ✅ Save filtered relevant questions
        relevant_file = os.path.join(self.output_folder, "relevant_questions.json")
        with open(relevant_file, "w", encoding="utf-8") as f:
            json.dump(relevant_output, f, indent=4)

        return relevant_output

    def chunk_text(self, text, max_tokens):
        """Splits text into smaller chunks based on token count."""
        words = text.split()
        chunks = []
        current_chunk = []
        current_tokens = 0

        for word in words:
            token_count = len(self.tokenizer.encode(word))
            if current_tokens + token_count > max_tokens:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_tokens = 0

            current_chunk.append(word)
            current_tokens += token_count

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks
