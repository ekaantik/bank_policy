from pymilvus import connections, utility

# Connect to Milvus
connections.connect(alias="default", host="localhost", port="19530")

# List all collections
existing_collections = utility.list_collections()
print("Existing collections:", existing_collections)
