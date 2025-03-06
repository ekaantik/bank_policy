import os
import json
import textwrap
from langchain_groq import ChatGroq

class KeywordExtractor:
    def __init__(self, chunk_size=4000):
        """Initialize the Groq model for extracting keywords and ensure output folder exists."""
        self.model = ChatGroq(model_name="mixtral-8x7b-32768", temperature=0)
        self.output_folder = "output"
        self.chunk_size = chunk_size  # Limit chunk size for API request
        os.makedirs(self.output_folder, exist_ok=True)

    def extract_keywords(self, policies):
        """
        Extracts keywords separately for each document and saves them in a formatted JSON file.
        
        Expected input:
        {
            "file1.docx": "policy text...",
            "file2.docx": "policy text..."
        }
        
        Expected output:
        {
            "file1.docx": {"keywords": [...]},
            "file2.docx": {"keywords": [...]}
        }
        """
        formatted_output = {}  # Dictionary to store keywords per file

        for filename, text in policies.items():
            print(f"🔹 Extracting keywords for: {filename}...")
            chunks = textwrap.wrap(text, self.chunk_size)  # Split text into manageable chunks
            all_keywords = set()  # Use a set to avoid duplicate keywords

            for chunk in chunks:
                prompt = f"""
                Extract the most important keywords (max 20) from the following bank policy text. 
                Focus on legal terms, financial terms, and policy-related terms.
                
                Text: 
                {chunk}
                
                Provide only a comma-separated list of keywords.
                """

                try:
                    response = self.model.invoke(prompt)
                    
                    # ✅ Fix: Directly access response.content instead of treating it as a list
                    if hasattr(response, "content"):
                        keywords = response.content.split(",")
                    else:
                        raise ValueError(f"Unexpected response format: {response}")

                    all_keywords.update([keyword.strip() for keyword in keywords if keyword.strip()])

                except Exception as e:
                    print(f"❌ Error extracting keywords for {filename}: {e}")

            # Store extracted keywords for the file
            formatted_output[filename] = {
                "keywords": sorted(list(all_keywords))  # Convert set back to sorted list
            }

        # Save keywords to JSON file
        keywords_file = os.path.join(self.output_folder, "keywords.json")
        with open(keywords_file, "w", encoding="utf-8") as f:
            json.dump(formatted_output, f, indent=4)

        return formatted_output
