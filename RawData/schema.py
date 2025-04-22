from pymilvus import connections, Collection

# Connect to Milvus
connections.connect(host='localhost', port='19530')

# Load collections
bank_collection = Collection('bank_policies')
vendor_collection = Collection('vendor_policies')

# Print schema
print("Bank Policies Schema:", bank_collection.schema)
print("Vendor Policies Schema:", vendor_collection.schema)

# Check if collections are empty
print("Bank Policies Num Entities:", bank_collection.num_entities)
print("Vendor Policies Num Entities:", vendor_collection.num_entities)