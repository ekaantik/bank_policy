import os
import docx  # Library to read .docx files
from pipeline import PolicyPipeline

# Define folder paths
BANK_POLICY_FOLDER = r"C:\Users\DC\internship\Policy checker\bank_policies"
CLIENT_POLICY_FOLDER = r"C:\Users\DC\internship\Policy checker\client_policy"

def read_policies_from_folder(folder_path):
    """Reads all .txt and .docx policy files and returns a dictionary {filename: text}."""
    policies = {}

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        
        if filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as file:
                policies[filename] = file.read().strip()  # Store text in dictionary
        
        elif filename.endswith(".docx"):
            doc = docx.Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs]).strip()
            policies[filename] = text  # Store text in dictionary

    if not policies:
        raise FileNotFoundError(f"❌ No policy files found in '{folder_path}'. Please add .txt or .docx files.")

    return policies

def read_client_policy():
    """Reads the client policy from a .txt file and returns as a string."""
    for filename in os.listdir(CLIENT_POLICY_FOLDER):
        file_path = os.path.join(CLIENT_POLICY_FOLDER, filename)

        if filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read().strip()  # Return text content

    raise FileNotFoundError("❌ No client policy file found in 'client_policy' folder. Please add a .txt file.")

# ✅ Read policies as dictionary
bank_policies = read_policies_from_folder(BANK_POLICY_FOLDER)

# ✅ Read client policy as string
client_policy_text = read_client_policy()

# ✅ Run the pipeline
pipeline = PolicyPipeline()
results = pipeline.run_pipeline(bank_policies, client_policy_text)

print("✅ Policy comparison completed. Results saved in 'output' folder.")
