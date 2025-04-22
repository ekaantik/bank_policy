from pymilvus import connections, utility

# Connect to Milvus
connections.connect(alias="default", host="localhost", port="19530")

# Get all existing collections
existing_collections = utility.list_collections()
print("Existing collections:", existing_collections)

# Drop all collections
for collection_name in existing_collections:
    print(f"⚠️ Dropping collection: {collection_name}")
    utility.drop_collection(collection_name)
    print(f"✅ Collection '{collection_name}' removed.")

print("🚀 All collections have been dropped successfully.")
