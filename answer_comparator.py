from sentence_transformers import SentenceTransformer, util
import pandas as pd
import os
from vector_store import VectorStore  # Import FAISS vector store

class AnswerComparator:
    def __init__(self):
        """Initialize the embedding model for similarity checking and FAISS vector store."""
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.vector_store = VectorStore()  # Use FAISS for retrieving answers
        self.output_folder = "output"
        os.makedirs(self.output_folder, exist_ok=True)  # Ensure output folder exists

    def compare_answers(self, relevant_questions, bank_policies, client_policy_text):
        """Compares answers from bank policies and client policy using similarity scoring and saves results to Excel."""
        comparison_results = []

        # ✅ Ensure input formats are correct
        if not isinstance(bank_policies, dict):
            raise ValueError("❌ Invalid format for `bank_policies`. Expected a dictionary.")

        if not isinstance(relevant_questions, dict):
            raise ValueError("❌ Invalid format for `relevant_questions`. Expected a dictionary.")

        if isinstance(client_policy_text, dict):
            client_policy_text = " ".join(str(value) for value in client_policy_text.values())
        elif isinstance(client_policy_text, list):
            client_policy_text = " ".join(str(item) for item in client_policy_text)
        elif not isinstance(client_policy_text, str):
            raise ValueError("❌ Invalid format for `client_policy_text`. Expected str, list, or dict.")

        # ✅ Create table header
        comparison_results.append([
            "Serial No", "Question", "Bank Policy Answer", "Bank Policy File",
            "Client Policy Answer", "Client Policy File", "Similarity Score"
        ])

        # ✅ Iterate over each bank policy file and process its relevant questions
        serial_number = 1
        for bank_filename, question_data in relevant_questions.items():
            if "relevant_questions" not in question_data:
                print(f"⚠️ Skipping {bank_filename}: Missing 'relevant_questions' key.")
                continue  # Skip invalid data

            for question in question_data["relevant_questions"]:
                # ✅ Retrieve answers from FAISS for **both** bank and client policies
                bank_answer, bank_source = self.retrieve_bank_answer(question)
                client_answer, client_source = self.retrieve_client_answer(question)

                # ✅ Compute similarity score safely
                similarity_score = 0.0
                if bank_answer.strip() and client_answer.strip():
                    bank_embedding = self.model.encode(bank_answer, convert_to_tensor=True)
                    client_embedding = self.model.encode(client_answer, convert_to_tensor=True)
                    similarity_score = util.pytorch_cos_sim(bank_embedding, client_embedding).item()

                # ✅ Append results with the **Bank & Client Policy File**
                comparison_results.append([
                    serial_number, question, bank_answer, bank_source, 
                    client_answer, client_source, similarity_score
                ])
                serial_number += 1  # ✅ Increment Serial Number

        # ✅ Save results to Excel
        results_df = pd.DataFrame(comparison_results[1:], columns=comparison_results[0])  # Convert list of lists to DataFrame
        results_file = os.path.join(self.output_folder, "comparison_results.xlsx")
        results_df.to_excel(results_file, index=False)

        print(f"✅ Results saved to {results_file}")
        return comparison_results  # ✅ Now returns a list of lists

    def retrieve_bank_answer(self, question):
        """Retrieves the most relevant answer from the bank policy using FAISS similarity search."""
        
        results = self.vector_store.retrieve_answers([question], is_client=False)  # Get dictionary result
        
        # ✅ Ensure we correctly extract the answer and source from the dictionary
        if question in results and isinstance(results[question], dict):  # Check if we got a valid result
            bank_answer = results[question].get("answer", "No relevant answer found.")
            bank_source = results[question].get("source", "Unknown")
        else:
            bank_answer = "No relevant answer found."
            bank_source = "Unknown"

        return bank_answer, bank_source


    def retrieve_client_answer(self, question):
        """Retrieves the most relevant answer from the client policy using FAISS similarity search."""

        results = self.vector_store.retrieve_answers([question], is_client=True)  # Get dictionary result
        
        # ✅ Ensure we correctly extract the answer and source from the dictionary
        if question in results and isinstance(results[question], dict):  # Check if we got a valid result
            client_answer = results[question].get("answer", "No relevant answer found.")
            client_source = results[question].get("source", "Unknown")
        else:
            client_answer = "No relevant answer found."
            client_source = "Unknown"

        return client_answer, client_source

