import json
import uuid
from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility
from embedding_model import get_embedding  
def connect_milvus():
    connections.connect(alias="default", host="192.168.114.213", port="19530")
    print("✅ Connected to Milvus")

def create_collection(collection_name, dim=1024):  
    if collection_name in utility.list_collections():
        Collection(name=collection_name).drop()
        print(f"🗑️ Dropped existing collection: {collection_name}")
    
    fields = [
        FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=36, is_primary=True, auto_id=False),
        FieldSchema(name="topic_name", dtype=DataType.VARCHAR, max_length=255),
        FieldSchema(name="full_paragraph", dtype=DataType.VARCHAR, max_length=5000),
        FieldSchema(name="keywords", dtype=DataType.VARCHAR, max_length=500),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim)  
    ]

    schema = CollectionSchema(fields, description=f"Embeddings for {collection_name}")

    collection = Collection(name=collection_name, schema=schema)
    collection.create_index(
        field_name="embedding",
        index_params={"metric_type": "L2", "index_type": "IVF_FLAT", "params": {"nlist": 128}}
    )
    print(f"✅ Created collection: {collection_name}")

def insert_data(collection_name, data):
    collection = Collection(name=collection_name)

    ids, topic_names, full_paragraphs, keywords_list, embeddings = [], [], [], [], []
    
    for item in data:
        embedding = get_embedding(item["full_paragraph"])[0]  
        ids.append(str(uuid.uuid4()))
        topic_names.append(item["topic_name"])
        full_paragraphs.append(item["full_paragraph"])
        keywords_list.append(", ".join(item["keywords"]))
        embeddings.append(embedding)

    collection.insert([ids, topic_names, full_paragraphs, keywords_list, embeddings])
    collection.load()
    print(f"✅ Inserted {len(data)} records into {collection_name}")

def store_policies():
    connect_milvus()

    

    with open("data/bank_policy.json", "r", encoding="utf-8") as f:
        bank_policies = json.load(f)
    create_collection("bank_policies", dim=1024)  
    insert_data("bank_policies", bank_policies)

    with open("data/vendor_policy.json", "r", encoding="utf-8") as f:
        vendor_policies = json.load(f)
    create_collection("vendor_policies", dim=1024)  
    insert_data("vendor_policies", vendor_policies)

    print("✅ All policies stored in Milvus!")

if __name__ == "__main__":
    store_policies()