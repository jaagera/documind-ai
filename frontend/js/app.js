
"use strict";

const API_BASE = "https://documind-ai-l8uy.onrender.com/api/v1";
const TOKEN_KEY = "documind_access_token";
const EMAIL_KEY = "documind_user_email";

// ------------------------------
// ELEMENTS
// ------------------------------

const authScreen = document.getElementById("auth-screen");
const appScreen = document.getElementById("app-screen");

const loginTab = document.getElementById("login-tab");
const registerTab = document.getElementById("register-tab");

const loginForm = document.getElementById("login-form");
const registerForm = document.getElementById("register-form");

const loginEmail = document.getElementById("login-email");
const loginPassword = document.getElementById("login-password");
const registerEmail = document.getElementById("register-email");
const registerPassword = document.getElementById("register-password");
const confirmPassword = document.getElementById("confirm-password");

const authMessage = document.getElementById("auth-message");

const loginButton = document.getElementById("login-button");
const registerButton = document.getElementById("register-button");
const logoutButton = document.getElementById("logout-button");

const accountEmail = document.getElementById("account-email");

const documentList = document.getElementById("document-list");
const fileInput = document.getElementById("document-input");
const selectedFile = document.getElementById("selected-file");
const uploadButton = document.getElementById("upload-button");

const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendButton = document.getElementById("send-button");
const chatMessages = document.getElementById("chat-messages");

// ------------------------------
// ELEMENT VALIDATION
// ------------------------------

const requiredElements = {
    authScreen: authScreen,
    appScreen: appScreen,
    loginTab: loginTab,
    registerTab: registerTab,
    loginForm: loginForm,
    registerForm: registerForm,

    loginEmail: loginEmail,
    loginPassword: loginPassword,
    registerEmail: registerEmail,
    registerPassword: registerPassword,
    confirmPassword: confirmPassword,

    authMessage: authMessage,
    loginButton: loginButton,
    registerButton: registerButton,
    logoutButton: logoutButton,
    accountEmail: accountEmail,
    documentList: documentList,
    fileInput: fileInput,
    selectedFile: selectedFile,
    uploadButton: uploadButton,
    chatForm: chatForm,
    questionInput: questionInput,
    sendButton: sendButton,
    chatMessages: chatMessages
};

const missingElements = Object.entries(requiredElements)
    .filter(function (entry) {
        return !entry[1];
    })
    .map(function (entry) {
        return entry[0];
    });

if (missingElements.length > 0) {
    console.error(
        "DocuMind AI initialization failed. Missing HTML elements:",
        missingElements
    );

    throw new Error(
        "Missing required HTML elements: " +
        missingElements.join(", ")
    );
}

// ------------------------------
// SESSION MANAGEMENT
// ------------------------------

let sessionVersion = 0;
let authAttempt = 0;

class SessionChangedError extends Error {
    constructor() {
        super("The session changed while this request was running.");
        this.name = "SessionChangedError";
    }
}

function getToken() {
    return sessionStorage.getItem(TOKEN_KEY);
}

function getSessionSnapshot() {
    return {
        token: getToken(),
        version: sessionVersion
    };
}

function isCurrentSession(snapshot) {
    return Boolean(
        snapshot &&
        snapshot.version === sessionVersion &&
        snapshot.token &&
        snapshot.token === getToken()
    );
}

function saveSession(token, email) {
    sessionVersion += 1;

    sessionStorage.setItem(TOKEN_KEY, token);
    sessionStorage.setItem(EMAIL_KEY, email);
}

function clearSession() {
    sessionVersion += 1;
    authAttempt += 1;

    sessionStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(EMAIL_KEY);
}

function tokenIsExpired(token) {
    if (!token || typeof token !== "string") {
        return true;
    }

    try {
        const parts = token.split(".");

        if (parts.length !== 3) {
            return true;
        }

        const base64 = parts[1]
            .replace(/-/g, "+")
            .replace(/_/g, "/");

        const padded = base64.padEnd(
            Math.ceil(base64.length / 4) * 4,
            "="
        );

        const payload = JSON.parse(atob(padded));

        if (
            typeof payload.exp !== "number" ||
            !Number.isFinite(payload.exp)
        ) {
            return true;
        }

        return payload.exp <= Math.floor(Date.now() / 1000) + 30;

    } catch (error) {
        console.warn("Could not validate stored token:", error);
        return true;
    }
}

// ------------------------------
// AUTHENTICATION MESSAGES
// ------------------------------

function showAuthMessage(message, type) {
    type = type || "error";

    authMessage.textContent = message;
    authMessage.className = "auth-message " + type;
}

function clearAuthMessage() {
    authMessage.textContent = "";
    authMessage.className = "auth-message";
}

// ------------------------------
// AUTHENTICATION TABS
// ------------------------------

function showLoginForm() {
    loginTab.classList.add("active");
    registerTab.classList.remove("active");

    loginForm.classList.remove("hidden");
    registerForm.classList.add("hidden");

    clearAuthMessage();
}

function showRegisterForm() {
    registerTab.classList.add("active");
    loginTab.classList.remove("active");

    registerForm.classList.remove("hidden");
    loginForm.classList.add("hidden");

    clearAuthMessage();
}

loginTab.addEventListener("click", showLoginForm);
registerTab.addEventListener("click", showRegisterForm);

// ------------------------------
// CHAT MANAGEMENT
// ------------------------------

function addMessage(content, sender) {
    const message = document.createElement("div");

    message.className = "chat-message " + sender;
    message.textContent = content;

    chatMessages.appendChild(message);

    chatMessages.scrollTop = chatMessages.scrollHeight;

    return message;
}

function resetChat() {
    chatMessages.replaceChildren();

    const welcome = document.createElement("div");
    welcome.className = "welcome-message";

    const heading = document.createElement("h3");
    heading.textContent = "Welcome to DocuMind AI!";

    const paragraph = document.createElement("p");

    paragraph.textContent =
        "Upload a document and ask me anything about its contents.";

    welcome.append(heading, paragraph);

    chatMessages.appendChild(welcome);
}

function displayAnswer(data) {
    const answer = addMessage(
        data.answer || "The assistant returned an empty response.",
        "assistant"
    );

    if (
        !Array.isArray(data.sources) ||
        data.sources.length === 0
    ) {
        return;
    }

    const sourcesHeading = document.createElement("strong");

    sourcesHeading.className = "sources-heading";
    sourcesHeading.textContent = "Sources";

    answer.appendChild(sourcesHeading);

    data.sources.forEach(function (source) {
        const sourceBox = document.createElement("div");
        sourceBox.className = "source-item";

        const title = document.createElement("strong");

        title.textContent =
            (source.filename || "Document") +
            " · Page " +
            (source.page ?? "N/A");

        const excerpt = document.createElement("p");
        excerpt.textContent = source.excerpt || "";

        sourceBox.append(title, excerpt);

        answer.appendChild(sourceBox);
    });

    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// ------------------------------
// DASHBOARD
// ------------------------------

function showDashboard(snapshot) {
    snapshot = snapshot || getSessionSnapshot();

    if (!snapshot.token || !isCurrentSession(snapshot)) {
        return;
    }

    authScreen.classList.add("hidden");
    appScreen.classList.remove("hidden");

    accountEmail.textContent =
        sessionStorage.getItem(EMAIL_KEY) || "";

    resetChat();

    loadDocuments(snapshot);
}

function showAuthentication() {
    appScreen.classList.add("hidden");
    authScreen.classList.remove("hidden");
}

// ------------------------------
// LOGOUT
// ------------------------------

function logout(message) {
    message = message || "";

    clearSession();

    resetChat();

    documentList.replaceChildren();

    const messageElement = document.createElement("p");

    messageElement.className = "empty-state";
    messageElement.textContent = "Sign in to view your documents.";

    documentList.appendChild(messageElement);

    fileInput.value = "";

    selectedFile.textContent =
        "Choose a PDF or TXT document";

    questionInput.value = "";
    accountEmail.textContent = "";

    uploadButton.disabled = false;
    uploadButton.textContent = "Upload Document";

    sendButton.disabled = false;
    sendButton.textContent = "Send";

    loginButton.disabled = false;
    loginButton.textContent = "Sign in";

    registerButton.disabled = false;
    registerButton.textContent = "Create account";

    showAuthentication();

    showLoginForm();

    loginForm.reset();
    registerForm.reset();

    if (message) {
        showAuthMessage(message, "success");
    }
}

// ------------------------------
// API HELPERS
// ------------------------------

function getErrorMessage(data, fallback) {
    if (typeof data?.detail === "string") {
        return data.detail;
    }

    if (Array.isArray(data?.detail)) {
        return data.detail
            .map(function (item) {
                return item.msg || "Invalid input";
            })
            .join(". ");
    }

    if (typeof data?.message === "string") {
        return data.message;
    }

    return fallback;
}

async function readResponse(response) {
    try {
        return await response.json();
    } catch (error) {
        return {};
    }
}

async function apiRequest(
    path,
    options,
    snapshot
) {
    options = options || {};
    snapshot = snapshot || getSessionSnapshot();

    if (!snapshot.token || !isCurrentSession(snapshot)) {
        throw new SessionChangedError();
    }

    const headers = new Headers(options.headers || {});

    headers.set(
        "Authorization",
        "Bearer " + snapshot.token
    );

    let response;

    try {
        response = await fetch(API_BASE + path, {
            ...options,
            headers: headers
        });

    } catch (error) {
        if (!isCurrentSession(snapshot)) {
            throw new SessionChangedError();
        }

        throw new Error(
            "Unable to connect to DocuMind AI. Check your internet connection and try again."
        );
    }

    if (!isCurrentSession(snapshot)) {
        throw new SessionChangedError();
    }

    if (response.status === 401) {
        logout("Your session has expired. Please sign in again.");

        throw new SessionChangedError();
    }

    const data = await readResponse(response);

    if (!isCurrentSession(snapshot)) {
        throw new SessionChangedError();
    }

    if (!response.ok) {
        throw new Error(
            getErrorMessage(
                data,
                "Request failed (" + response.status + ")."
            )
        );
    }

    return data;
}

// ------------------------------
// LOGIN
// ------------------------------

loginForm.addEventListener("submit", async function (event) {
    event.preventDefault();

    clearAuthMessage();

    const email = loginEmail.value.trim();
    const password = loginPassword.value;

    if (!email || !password) {
        showAuthMessage(
            "Enter your email address and password."
        );
        return;
    }

    const attempt = ++authAttempt;

    const formData = new URLSearchParams();

    formData.append("username", email);
    formData.append("password", password);

    loginButton.disabled = true;
    loginButton.textContent = "Signing in...";

    try {
        const response = await fetch(API_BASE + "/auth/login", {
            method: "POST",
            headers: {
                "Content-Type": "application/x-www-form-urlencoded"
            },
            body: formData.toString()
        });

        const data = await readResponse(response);

        if (attempt !== authAttempt) {
            return;
        }

        if (!response.ok) {
            throw new Error(
                getErrorMessage(
                    data,
                    "Login failed. Check your email and password."
                )
            );
        }

        if (!data.access_token) {
            throw new Error(
                "The server did not return an access token."
            );
        }

        if (tokenIsExpired(data.access_token)) {
            throw new Error(
                "The server returned an invalid or expired session. Please try again."
            );
        }

        saveSession(data.access_token, email);

        loginForm.reset();

        showDashboard();

    } catch (error) {
        if (attempt !== authAttempt) {
            return;
        }

        showAuthMessage(error.message);

        console.error("Login error:", error);

    } finally {
        if (attempt === authAttempt) {
            loginButton.disabled = false;
            loginButton.textContent = "Sign in";
        }
    }
});

// ------------------------------
// REGISTRATION
// ------------------------------

registerForm.addEventListener("submit", async function (event) {
    event.preventDefault();

    clearAuthMessage();

    const email = registerEmail.value.trim();
    const password = registerPassword.value;
    const confirmPasswordValue = confirmPassword.value;

    if (!email) {
        showAuthMessage("Enter your email address.");
        return;
    }

    if (password.length < 12) {
        showAuthMessage(
            "Password must contain at least 12 characters."
        );
        return;
    }

    if (password.length > 128) {
        showAuthMessage(
            "Password must not exceed 128 characters."
        );
        return;
    }

    if (password !== confirmPasswordValue) {
        showAuthMessage("The passwords do not match.");
        return;
    }

    const attempt = ++authAttempt;

    registerButton.disabled = true;
    registerButton.textContent = "Creating account...";

    try {
        const response = await fetch(API_BASE + "/auth/register", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                email: email,
                password: password
            })
        });

        const data = await readResponse(response);

        if (attempt !== authAttempt) {
            return;
        }

        if (!response.ok) {
            throw new Error(
                getErrorMessage(
                    data,
                    "Registration failed. Please try again."
                )
            );
        }

        registerForm.reset();

        showLoginForm();

        loginEmail.value = email;

        showAuthMessage(
            data.message ||
            "Account created successfully. Please sign in.",
            "success"
        );

    } catch (error) {
        if (attempt !== authAttempt) {
            return;
        }

        showAuthMessage(error.message);

        console.error("Registration error:", error);

    } finally {
        if (attempt === authAttempt) {
            registerButton.disabled = false;
            registerButton.textContent = "Create account";
        }
    }
});

// ------------------------------
// LOGOUT EVENT
// ------------------------------

logoutButton.addEventListener("click", function () {
    logout("You have signed out.");
});

// ------------------------------
// DOCUMENT DISPLAY
// ------------------------------

function displayDocuments(documents, snapshot) {
    if (!isCurrentSession(snapshot)) {
        return;
    }

    documentList.replaceChildren();

    if (!Array.isArray(documents) || documents.length === 0) {
        const emptyMessage = document.createElement("p");

        emptyMessage.className = "empty-state";
        emptyMessage.textContent = "No documents uploaded yet.";

        documentList.appendChild(emptyMessage);

        return;
    }

    documents.forEach(function (doc) {
        const item = document.createElement("div");
        item.className = "document-item";

        const details = document.createElement("div");
        details.className = "document-details";

        const filename = document.createElement("strong");

        filename.textContent =
            doc.filename || "Untitled document";

        const metadata = document.createElement("p");

        const fileType = doc.file_type
            ? String(doc.file_type).toUpperCase()
            : "DOCUMENT";

        const pages = doc.pages ?? "N/A";
        const chunks = doc.chunks ?? "N/A";

        metadata.textContent =
            fileType + " · " + pages + " pages · " + chunks + " chunks";

        const deleteButton = document.createElement("button");

        deleteButton.type = "button";
        deleteButton.className = "delete-button";
        deleteButton.textContent = "Delete";

        deleteButton.addEventListener("click", function () {
            deleteDocument(
                doc.id,
                deleteButton,
                snapshot
            );
        });

        details.append(filename, metadata);

        item.append(details, deleteButton);

        documentList.appendChild(item);
    });
}

// ------------------------------
// LOAD DOCUMENTS
// ------------------------------

async function loadDocuments(snapshot) {
    snapshot = snapshot || getSessionSnapshot();

    if (!snapshot.token || !isCurrentSession(snapshot)) {
        return;
    }

    documentList.textContent = "Loading your documents...";

    try {
        const data = await apiRequest(
            "/documents",
            {},
            snapshot
        );

        if (!isCurrentSession(snapshot)) {
            return;
        }

        displayDocuments(data.documents, snapshot);

    } catch (error) {
        if (
            error instanceof SessionChangedError ||
            !isCurrentSession(snapshot)
        ) {
            return;
        }

        console.error("Document loading error:", error);

        documentList.textContent = error.message;
    }
}

// ------------------------------
// UPLOAD DOCUMENT
// ------------------------------

async function uploadDocument() {
    const snapshot = getSessionSnapshot();

    if (!snapshot.token) {
        logout("Please sign in to upload documents.");
        return;
    }

    const file = fileInput.files[0];

    if (!file) {
        alert("Please choose a PDF or TXT file.");
        return;
    }

    const extension = file.name
        .toLowerCase()
        .slice(file.name.lastIndexOf("."));

    if ([".pdf", ".txt"].indexOf(extension) === -1) {
        alert("Only PDF and TXT documents are supported.");
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        alert("File size must not exceed 10 MB.");
        return;
    }

    const formData = new FormData();

    formData.append("file", file);

    uploadButton.disabled = true;
    uploadButton.textContent = "Uploading...";

    try {
        const data = await apiRequest(
            "/documents/upload",
            {
                method: "POST",
                body: formData
            },
            snapshot
        );

        if (!isCurrentSession(snapshot)) {
            return;
        }

        alert(
            data.message || "Document uploaded successfully."
        );

        fileInput.value = "";

        selectedFile.textContent =
            "Choose a PDF or TXT document";

        await loadDocuments(snapshot);

    } catch (error) {
        if (
            error instanceof SessionChangedError ||
            !isCurrentSession(snapshot)
        ) {
            return;
        }

        alert(error.message);

        console.error("Upload error:", error);

    } finally {
        if (isCurrentSession(snapshot)) {
            uploadButton.disabled = false;
            uploadButton.textContent = "Upload Document";
        }
    }
}

// ------------------------------
// DELETE DOCUMENT
// ------------------------------

async function deleteDocument(id, button, snapshot) {
    if (!snapshot.token || !isCurrentSession(snapshot)) {
        return;
    }

    if (!id) {
        alert("This document has no valid ID.");
        return;
    }

    if (!confirm("Are you sure you want to delete this document?")) {
        return;
    }

    button.disabled = true;
    button.textContent = "Deleting...";

    try {
        const data = await apiRequest(
            "/documents/" + encodeURIComponent(id),
            {
                method: "DELETE"
            },
            snapshot
        );

        if (!isCurrentSession(snapshot)) {
            return;
        }

        await loadDocuments(snapshot);

        if (isCurrentSession(snapshot)) {
            alert(
                data.message || "Document deleted successfully."
            );
        }

    } catch (error) {
        if (
            error instanceof SessionChangedError ||
            !isCurrentSession(snapshot)
        ) {
            return;
        }

        alert(error.message);

        console.error("Delete error:", error);

        button.disabled = false;
        button.textContent = "Delete";
    }
}

// ------------------------------
// DOCUMENT EVENT LISTENERS
// ------------------------------

uploadButton.addEventListener("click", uploadDocument);

fileInput.addEventListener("change", function () {
    selectedFile.textContent = fileInput.files.length
        ? fileInput.files[0].name
        : "Choose a PDF or TXT document";
});

// ------------------------------
// AI CHAT
// ------------------------------

async function askQuestion(question, snapshot) {
    if (!snapshot.token || !isCurrentSession(snapshot)) {
        return;
    }

    sendButton.disabled = true;
    sendButton.textContent = "Thinking...";

    const loadingMessage = addMessage(
        "Thinking...",
        "assistant"
    );

    try {
        const data = await apiRequest(
            "/chat/ask",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    question: question,
                    top_k: 4
                })
            },
            snapshot
        );

        if (!isCurrentSession(snapshot)) {
            return;
        }

        loadingMessage.remove();

        displayAnswer(data);

    } catch (error) {
        if (
            error instanceof SessionChangedError ||
            !isCurrentSession(snapshot)
        ) {
            return;
        }

        loadingMessage.textContent = error.message;

        console.error("Chat error:", error);

    } finally {
        if (isCurrentSession(snapshot)) {
            sendButton.disabled = false;
            sendButton.textContent = "Send";
        }
    }
}

// ------------------------------
// CHAT FORM
// ------------------------------

chatForm.addEventListener("submit", async function (event) {
    event.preventDefault();

    const snapshot = getSessionSnapshot();

    const question = questionInput.value.trim();

    if (!snapshot.token) {
        logout("Please sign in to use AI chat.");
        return;
    }

    if (question.length < 3 || question.length > 2000) {
        alert(
            "Your question must contain between 3 and 2000 characters."
        );
        return;
    }

    addMessage(question, "user");

    questionInput.value = "";

    await askQuestion(question, snapshot);
});

// ------------------------------
// NAVIGATION
// ------------------------------

document.querySelectorAll(".nav-link").forEach(function (link) {
    link.addEventListener("click", function () {
        document.querySelectorAll(".nav-link").forEach(function (item) {
            item.classList.remove("active");
        });

        link.classList.add("active");
    });
});

// ------------------------------
// APPLICATION STARTUP
// ------------------------------

function initializeApp() {
    resetChat();

    const token = getToken();

    if (token && !tokenIsExpired(token)) {
        showDashboard();
        return;
    }

    if (token) {
        clearSession();
    }

    showAuthentication();

    showLoginForm();
}

initializeApp();
