
const API_BASE = "https://documind-ai-l8uy.onrender.com/api/v1";

// Get HTML elements
const documentList = document.getElementById("document-list");
const fileInput = document.getElementById("document-input");
const uploadButton = document.getElementById("upload-button");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const chatMessages = document.getElementById("chat-messages");

// Display messages in the chat
function addMessage(content, sender) {
    const message = document.createElement("div");
    message.className = `chat-message ${sender}`;
    message.textContent = content;

    chatMessages.appendChild(message);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    return message;
}

// Display documents
function displayDocuments(documents) {
    documentList.replaceChildren();

    if (documents.length === 0) {
        const emptyMessage = document.createElement("p");
        emptyMessage.textContent = "No documents uploaded yet.";
        documentList.appendChild(emptyMessage);
        return;
    }

    documents.forEach((doc) => {
        const item = document.createElement("div");
        item.className = "document-item";

        const details = document.createElement("div");

        const filename = document.createElement("strong");
        filename.textContent = doc.filename;

        const metadata = document.createElement("p");
        metadata.textContent =
            `${doc.file_type.toUpperCase()} · ` +
            `${doc.pages} pages · ${doc.chunks} chunks`;

        const deleteButton = document.createElement("button");
        deleteButton.textContent = "Delete";
        deleteButton.type = "button";

        deleteButton.addEventListener("click", () => {
            deleteDocument(doc.id, deleteButton);
        });

        details.append(filename, metadata);
        item.append(details, deleteButton);

        documentList.appendChild(item);
    });
}

// Load documents from backend
async function loadDocuments() {
    try {
        const response = await fetch(`${API_BASE}/documents`);

        if (!response.ok) {
            throw new Error("Could not load documents.");
        }

        const data = await response.json();
        displayDocuments(data.documents);

    } catch (error) {
        console.error("Document loading error:", error);
        documentList.textContent = "Unable to load documents. Please refresh.";
    }
}

// Upload document
async function uploadDocument() {
    const file = fileInput.files[0];

    if (!file) {
        alert("Please choose a PDF or TXT file.");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    uploadButton.disabled = true;
    uploadButton.textContent = "Uploading...";

    try {
        const response = await fetch(`${API_BASE}/documents/upload`, {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Upload failed.");
        }

        alert("Document uploaded successfully!");

        fileInput.value = "";
        await loadDocuments();

    } catch (error) {
        alert(error.message);
        console.error(error);

    } finally {
        uploadButton.disabled = false;
        uploadButton.textContent = "Upload Document";
    }
}

// Delete document
async function deleteDocument(id, button) {
    if (!confirm("Are you sure you want to delete this document?")) {
        return;
    }

    button.disabled = true;

    try {
        const response = await fetch(
            `${API_BASE}/documents/${id}`,
            { method: "DELETE" }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Delete failed.");
        }

        await loadDocuments();

    } catch (error) {
        alert(error.message);
        button.disabled = false;
    }
}

// Display AI response and sources
function displayAnswer(data) {
    const answer = addMessage(data.answer, "assistant");

    data.sources.forEach((source) => {
        const sourceBox = document.createElement("div");
        sourceBox.className = "source-item";

        const title = document.createElement("strong");
        title.textContent =
            `${source.filename} · Page ${source.page ?? "N/A"}`;

        const excerpt = document.createElement("p");
        excerpt.textContent = source.excerpt;

        sourceBox.append(title, excerpt);
        answer.appendChild(sourceBox);
    });
}

// Ask a question
async function askQuestion(question) {
    const button = chatForm.querySelector("button");
    button.disabled = true;

    const loadingMessage = addMessage("Thinking...", "assistant");

    try {
        const response = await fetch(`${API_BASE}/chat/ask`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question: question,
                top_k: 4
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Question failed.");
        }

        loadingMessage.remove();
        displayAnswer(data);

    } catch (error) {
        loadingMessage.textContent = error.message;
        console.error(error);

    } finally {
        button.disabled = false;
    }
}

// Event listeners
uploadButton.addEventListener("click", uploadDocument);

chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const question = questionInput.value.trim();

    if (question.length < 3) {
        return;
    }

    addMessage(question, "user");
    questionInput.value = "";

    await askQuestion(question);
});

// Initialize application
loadDocuments();

