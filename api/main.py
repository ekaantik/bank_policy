import sys
import os
import glob
import time
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import json
from extract_sections import extract_structured_sections, load_docx_text
from check_compliance import check_compliance_with_milvus
from store_milvus import store_in_milvus
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update with your frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

# Store the latest bank and vendor policy JSON filenames
latest_bank_json = None
latest_vendor_json = None

@app.post("/upload-policy/")
async def upload_policy(file: UploadFile = File(...), is_bank: bool = False):
    """
    Upload a policy document (.docx), process it into JSON, and store in Milvus.
    JSON filename and Milvus collection are based on the uploaded file's name (e.g., bank1.json, bank1 for bank1.docx).
    is_bank: True if this is a bank policy, False for vendor policy, used to track the latest JSON.
    """
    logger.debug(f"Received file: {file.filename}, is_bank: {is_bank}")
    try:
        if not file.filename.endswith(".docx"):
            raise HTTPException(status_code=400, detail="Only .docx files are supported")
        
        # Save uploaded file
        file_path = os.path.join("data", file.filename)
        logger.debug(f"Saving file to: {file_path}")
        with open(file_path, "wb") as f:
            f.write(await file.read())
        logger.info(f"Uploaded file saved: {file_path}")
        
        # Generate JSON filename and collection name from uploaded file (remove .docx)
        base_filename = os.path.splitext(file.filename)[0]
        json_filename = f"{base_filename}.json"
        collection_name = base_filename.replace(" ", "_").lower()  # Replace spaces with underscores, lowercase
        logger.debug(f"Extracting sections for file: {file.filename}, JSON: {json_filename}, Collection: {collection_name}")
        
        # Extract structured sections (pass base_filename for context)
        data = extract_structured_sections(file_path, base_filename)
        logger.info(f"Extracted structured sections from {file.filename}")
        
        # Save to JSON
        json_path = os.path.join("data", json_filename)
        logger.debug(f"Saving JSON to: {json_path}")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info(f"JSON file created: {json_path}")
        
        # Store in Milvus
        logger.debug(f"Storing in Milvus collection: {collection_name}")
        store_in_milvus(json_path, collection_name)
        logger.info(f"Data stored in Milvus collection: {collection_name}")
        
        # Update latest bank or vendor policy JSON
        global latest_bank_json, latest_vendor_json
        if is_bank:
            latest_bank_json = json_filename
            logger.debug(f"Updated latest bank policy JSON: {latest_bank_json}")
        else:
            latest_vendor_json = json_filename
            logger.debug(f"Updated latest vendor policy JSON: {latest_vendor_json}")
        
        return {
            "message": f"File '{file.filename}' successfully uploaded, processed, JSON created as '{json_filename}', and stored in Milvus collection '{collection_name}'",
            "json_file": json_filename,
            "milvus_collection": collection_name
        }
    except Exception as e:
        logger.error(f"Error processing file '{file.filename}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing file '{file.filename}': {str(e)}")

@app.post("/generate-questions/")
async def generate_questions():
    """
    Generate compliance questions from the latest bank policy JSON file (e.g., bank1.json for bank1.docx).
    Creates or overwrites bank_questions.json.
    """
    try:
        global latest_bank_json
        if not latest_bank_json:
            raise HTTPException(status_code=404, detail="No bank policy JSON file has been uploaded")
        
        json_path = os.path.join("data", latest_bank_json)
        questions_path = os.path.join("data", "bank_questions.json")
        logger.debug(f"Using bank policy JSON: {latest_bank_json}")
        
        if not os.path.exists(json_path):
            raise HTTPException(status_code=404, detail=f"JSON file '{latest_bank_json}' not found")
        
        from generate_questions import generate_questions_from_policy
        try:
            generate_questions_from_policy(json_path)
        except Exception as e:
            logger.error(f"Error in generate_questions_from_policy: {e}")
            # Create an empty bank_questions.json if generation fails
            with open(questions_path, "w", encoding="utf-8") as f:
                json.dump({}, f, indent=2)
            logger.info(f"Created empty bank_questions.json due to generation error")
        
        # Check if bank_questions.json exists
        if not os.path.exists(questions_path):
            logger.warning(f"bank_questions.json not found; creating empty file")
            with open(questions_path, "w", encoding="utf-8") as f:
                json.dump({}, f, indent=2)
        
        # Read bank_questions.json
        with open(questions_path, "r", encoding="utf-8") as f:
            questions = json.load(f)
        
        return {"message": f"Questions generated from '{latest_bank_json}'", "questions": questions}
    except Exception as e:
        logger.error(f"Error generating questions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/check-compliance/")
async def run_compliance_check():
    """
    Check vendor compliance against the latest bank policy using the latest bank and vendor JSON files.
    """
    try:
        global latest_bank_json, latest_vendor_json
        if not latest_bank_json:
            raise HTTPException(status_code=404, detail="No bank policy JSON file has been uploaded")
        if not latest_vendor_json:
            raise HTTPException(status_code=404, detail="No vendor policy JSON file has been uploaded")
        
        bank_json_path = os.path.join("data", latest_bank_json)
        vendor_json_path = os.path.join("data", latest_vendor_json)
        questions_path = os.path.join("data", "bank_questions.json")
        
        required_files = [latest_bank_json, latest_vendor_json]
        for file in required_files:
            if not os.path.exists(os.path.join("data", file)):
                raise HTTPException(status_code=404, detail=f"File '{file}' not found")
        
        # Check if bank_questions.json exists; create empty if not
        if not os.path.exists(questions_path):
            logger.warning(f"bank_questions.json not found; creating empty file")
            with open(questions_path, "w", encoding="utf-8") as f:
                json.dump({}, f, indent=2)
        
        logger.debug(f"Checking compliance with bank JSON: {latest_bank_json}, vendor JSON: {latest_vendor_json}")
        check_compliance(bank_json_path, vendor_json_path)  # Pass dynamic paths
        with open(os.path.join("data", "compliance_results.json"), "r", encoding="utf-8") as f:
            results = json.load(f)
        
        return {"message": f"Compliance check completed using '{latest_bank_json}' and '{latest_vendor_json}'", "results": results}
    except Exception as e:
        logger.error(f"Error checking compliance: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/get-results/")
async def get_results(file_type: str = "compliance"):
    """
    Retrieve generated questions or compliance results.
    file_type: 'questions' or 'compliance'
    """
    try:
        if file_type == "questions":
            file_path = os.path.join("data", "bank_questions.json")
        elif file_type == "compliance":
            file_path = os.path.join("data", "compliance_results.json")
        else:
            raise HTTPException(status_code=400, detail="Invalid file_type. Use 'questions' or 'compliance'")
        
        if not os.path.exists(file_path):
            logger.warning(f"{file_type} file not found; creating empty file")
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump({}, f, indent=2)
        
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        return {"data": data}
    except Exception as e:
        logger.error(f"Error retrieving results: {e}")
        raise HTTPException(status_code=500, detail=str(e))