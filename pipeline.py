import os
import json
import pandas as pd
from vector_store import VectorStore
from question_generator import QuestionGenerator
from answer_comparator import AnswerComparator
from keyword_extractor import KeywordExtractor

class PolicyPipeline:
    def __init__(self):
        """Initialize all components and create the output folder."""
        self.vector_store = VectorStore()
        self.generator = QuestionGenerator()
        self.comparator = AnswerComparator()
        self.extractor = KeywordExtractor()
        
        # Create output directory
        self.output_folder = "output"
        os.makedirs(self.output_folder, exist_ok=True)

    def run_pipeline(self, bank_policies, client_policy_text):
        """Runs the policy comparison pipeline."""
        
        if not isinstance(bank_policies, dict) or not bank_policies:
            raise ValueError("❌ Invalid bank policies. Expected a non-empty dictionary.")
        if not isinstance(client_policy_text, str) or not client_policy_text.strip():
            raise ValueError("❌ Invalid client policy. Expected a non-empty string.")

        print("✅ Step 1: Storing policies in vector database...")
        self.vector_store.store_policies(bank_policies)  # Store bank policies
        self.vector_store.store_policies({"client_policy": client_policy_text}, is_client=True)  # Store client policy separately

        # ✅ Step 2: Extract keywords from bank policies
        print("✅ Step 2: Extracting keywords from bank policies...")
        bank_keywords_data = self.extractor.extract_keywords(bank_policies)
        self.save_json(bank_keywords_data, "keywords.json")

        # Extract keywords as a set for filtering
        bank_keywords = set()
        for file_data in bank_keywords_data.values():
            bank_keywords.update(file_data.get("keywords", []))

        # ✅ Step 3: Generate questions from bank policies
        print("✅ Step 3: Generating questions from bank policies...")
        generated_questions_data = self.generator.generate_questions(bank_policies)
        self.save_json(generated_questions_data, "questions.json")

        # ✅ Step 4: Filter relevant questions based on keywords
        print("✅ Step 4: Filtering relevant questions...")
        relevant_questions = self.generator.filter_relevant_questions(
            generated_questions_data, bank_keywords, client_policy_text
        )
        self.save_json(relevant_questions, "relevant_questions.json")

        # ✅ Step 5: Retrieve answers from both bank and client policies
        print("✅ Step 5: Retrieving answers from bank and client policies...")
        comparison_results = self.comparator.compare_answers(relevant_questions, bank_policies, client_policy_text)

        # ✅ Step 6: Save results to Excel
        self.save_to_excel(comparison_results)
        return comparison_results

    def save_json(self, data, filename):
        """Saves structured data (questions & keywords) to a JSON file."""
        file_path = os.path.join(self.output_folder, filename)

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            print(f"✅ Saved {filename} to {file_path}")
        except Exception as e:
            print(f"❌ Error saving {filename}: {e}")

    def save_to_excel(self, results):
        """Saves comparison results to an Excel file."""
        file_path = os.path.join(self.output_folder, "comparison_results.xlsx")

        if not isinstance(results, list) or not results or not isinstance(results[0], list):
            print("❌ Error: Invalid results format. Expected a list of lists.")
            return

        df = pd.DataFrame(results, columns=[
            "Serial No.", "Question", "Bank Policy Answer", "Bank Policy File", 
            "Client Policy Answer", "Client Policy File", "Similarity Score"
        ])
        df.to_excel(file_path, index=False)

        print(f"✅ Results saved to {file_path}")
