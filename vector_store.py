from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

class VectorStore:
    def __init__(self, faiss_index_path="faiss_index", client_index_path="client_faiss_index"):
        """Initialize FAISS vector store and embedding model."""
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.bank_vector_store = None
        self.client_vector_store = None
        self.faiss_index_path = faiss_index_path  # Path for bank policy index
        self.client_index_path = client_index_path  # Path for client policy index

        # Load existing indices if available
        if os.path.exists(self.faiss_index_path):
            self.bank_vector_store = self.load_index(self.faiss_index_path)
        if os.path.exists(self.client_index_path):
            self.client_vector_store = self.load_index(self.client_index_path)

    def store_policies(self, policies, is_client=False):
        """Stores policies in FAISS vector store along with filenames."""
        if not policies or not isinstance(policies, dict):
            raise ValueError("No policies provided to store. Expected a dictionary of {filename: text}.")

        store_path = self.client_index_path if is_client else self.faiss_index_path
        vector_store = FAISS.from_texts(
            list(policies.values()),  # Store policy text
            self.embeddings,
            metadatas=[{"filename": filename} for filename in policies.keys()]  # Store filenames as metadata
        )

        # Save index
        vector_store.save_local(store_path)

        # Assign to correct store
        if is_client:
            self.client_vector_store = vector_store
        else:
            self.bank_vector_store = vector_store

    def search_similar(self, query, is_client=False, top_k=5):
        """Searches for top_k similar policies using FAISS and returns both text & source filename."""
        vector_store = self.client_vector_store if is_client else self.bank_vector_store
        if not vector_store:
            raise ValueError("Vector store is not initialized. Call store_policies first.")

        query_embedding = self.embeddings.embed_query(query)
        results = vector_store.similarity_search_by_vector(query_embedding, k=top_k)

        return [
            {"text": doc.page_content, "filename": doc.metadata.get("filename", "Unknown")}
            for doc in results
        ]

    def retrieve_answers(self, questions, is_client=True):
        """
        Retrieves relevant sections from the policy (client or bank) that match the given questions.
        Returns both answer text and source filename.
        """
        vector_store = self.client_vector_store if is_client else self.bank_vector_store
        if not vector_store:
            raise ValueError(f"{'Client' if is_client else 'Bank'} vector store is not initialized. Call store_policies first.")

        answers = {}
        for question in questions:
            results = self.search_similar(question, is_client=is_client, top_k=1)
            if results:
                answers[question] = {
                    "answer": results[0]["text"], 
                    "source": results[0]["filename"]
                }
            else:
                answers[question] = {"answer": "No relevant answer found.", "source": "Unknown"}

        return answers

    def load_index(self, path):
        """Loads a FAISS index from disk."""
        try:
            return FAISS.load_local(
                path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
        except Exception as e:
            print(f"⚠ Failed to load FAISS index from {path}: {e}")
            return None
