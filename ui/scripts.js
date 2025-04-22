const API_BASE_URL = "http://localhost:8000";

function setStatus(message, type = "info") {
    const statusDiv = document.getElementById("upload-status");
    const color = type === "error" ? "red" : type === "success" ? "green" : "blue";
    statusDiv.innerHTML = `<p style="color: ${color};">${message}</p>`;
}

async function uploadPolicy(inputId, isBank = false) {
    const input = document.getElementById(inputId);
    if (!input.files.length) {
        setStatus("Please select a file", "error");
        return;
    }

    const formData = new FormData();
    formData.append("file", input.files[0]);
    formData.append("is_bank", isBank);

    // Log FormData for debugging
    console.log(`Uploading file: ${input.files[0].name}, is_bank: ${isBank}`);
    for (let [key, value] of formData.entries()) {
        console.log(`FormData entry: ${key}=${value.name || value}`);
    }

    try {
        setStatus("Uploading...");
        const response = await fetch(`${API_BASE_URL}/upload-policy/`, {
            method: "POST",
            body: formData
        });

        const result = await response.json();
        if (response.ok) {
            setStatus(result.message, "success");
        } else {
            setStatus(result.detail || "Upload failed", "error");
        }
    } catch (error) {
        setStatus(`Upload error: ${error.message}`, "error");
    }
}

async function generateQuestions() {
    try {
        setStatus("Generating questions...");
        console.log(`Sending request to: ${API_BASE_URL}/generate-questions/`);
        const response = await fetch(`${API_BASE_URL}/generate-questions/`, {
            method: "POST"
        });

        const result = await response.json();
        if (response.ok) {
            setStatus(result.message, "success");
        } else {
            setStatus(result.detail || "Failed to generate questions", "error");
        }
    } catch (error) {
        setStatus(`Error: ${error.message}`, "error");
    }
}

async function checkCompliance() {
    try {
        setStatus("Checking compliance...");
        console.log(`Sending request to: ${API_BASE_URL}/check-compliance/`);
        const response = await fetch(`${API_BASE_URL}/check-compliance/`, {
            method: "POST"
        });

        const result = await response.json();
        if (response.ok) {
            setStatus(result.message, "success");
        } else {
            setStatus(result.detail || "Compliance check failed", "error");
        }
    } catch (error) {
        setStatus(`Error: ${error.message}`, "error");
    }
}

async function showResults(type) {
    const resultsDiv = document.getElementById("results");
    try {
        setStatus("Loading results...");
        console.log(`Sending request to: ${API_BASE_URL}/get-results/?file_type=${type}`);
        const response = await fetch(`${API_BASE_URL}/get-results/?file_type=${type}`);
        const result = await response.json();

        if (response.ok) {
            resultsDiv.innerHTML = `<pre>${JSON.stringify(result.data, null, 2)}</pre>`;
            setStatus("Results loaded", "success");
        } else {
            resultsDiv.innerHTML = "";
            setStatus(result.detail || "Error loading results", "error");
        }
    } catch (error) {
        resultsDiv.innerHTML = "";
        setStatus(`Fetch error: ${error.message}`, "error");
    }
}