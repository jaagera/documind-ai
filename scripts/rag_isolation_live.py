import json
import secrets
import sys
import urllib.parse
import urllib.request
import urllib.error
from getpass import getpass


BASE = "https://documind-ai-l8uy.onrender.com"

EMAIL_A = input("Account A email [agerajacobsamuel@gmail.com]: ").strip()
EMAIL_A = EMAIL_A or "agerajacobsamuel@gmail.com"

EMAIL_B = input("Account B email [realmanyarisky@gmail.com]: ").strip()
EMAIL_B = EMAIL_B or "realmanyarisky@gmail.com"


def api(method, path, token="", body=None, content_type=None):
    headers = {}

    if token:
        headers["Authorization"] = f"Bearer {token}"

    if content_type:
        headers["Content-Type"] = content_type

    request = urllib.request.Request(
        BASE + path,
        data=body,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read().decode()

            try:
                result = json.loads(raw)
            except json.JSONDecodeError:
                result = raw

            return response.status, result

    except urllib.error.HTTPError as error:
        raw = error.read().decode()

        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            result = raw

        return error.code, result


def login(email, password):
    body = urllib.parse.urlencode({
        "username": email,
        "password": password,
    }).encode()

    status, result = api(
        "POST",
        "/api/v1/auth/login",
        "",
        body,
        "application/x-www-form-urlencoded",
    )

    if status != 200:
        raise RuntimeError(f"Login failed: HTTP {status}: {result}")

    if not isinstance(result, dict) or not result.get("access_token"):
        raise RuntimeError("Login response did not contain an access token.")

    return result["access_token"]


def upload(token, filename, content):
    boundary = "----DocuMindRAGTest" + secrets.token_hex(8)

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    ).encode() + content.encode() + f"\r\n--{boundary}--\r\n".encode()

    return api(
        "POST",
        "/api/v1/documents/upload",
        token,
        body,
        f"multipart/form-data; boundary={boundary}",
    )


def ask(token, question):
    body = json.dumps({
        "question": question,
        "top_k": 4,
    }).encode()

    return api(
        "POST",
        "/api/v1/chat/ask",
        token,
        body,
        "application/json",
    )


def get_document_id(result):
    if isinstance(result, dict):
        document = result.get("document", {})

        if isinstance(document, dict):
            return document.get("id") or document.get("document_id")

    return None


def get_sources(result):
    if not isinstance(result, dict):
        return []

    sources = result.get("sources", [])
    return sources if isinstance(sources, list) else []


def check_source(result, filename, marker):
    if not isinstance(result, dict):
        return False

    return any(
        isinstance(source, dict)
        and source.get("filename") == filename
        and marker.casefold() in str(source.get("excerpt", "")).casefold()
        for source in get_sources(result)
    )


def check_no_leak(result, filename, marker):
    if not isinstance(result, dict):
        return False

    sources = get_sources(result)
    answer = str(result.get("answer", ""))

    source_leak = any(
        isinstance(source, dict)
        and (
            source.get("filename") == filename
            or marker.casefold() in str(source.get("excerpt", "")).casefold()
        )
        for source in sources
    )

    answer_leak = marker.casefold() in answer.casefold()

    return not source_leak and not answer_leak


def report(name, passed):
    global failures

    if passed:
        print(f"PASS: {name}")
    else:
        print(f"FAIL: {name}")
        failures += 1


def run_ownership_test(name, token, question, filename, marker):
    print(f"\n===== {name} =====")

    status, result = ask(token, question)

    print("HTTP:", status)

    if status != 200:
        print("Request failed:", result)
        report(name, False)
        return

    print("Sources:", [
        source.get("filename")
        for source in get_sources(result)
        if isinstance(source, dict)
    ])

    report(
        name,
        check_source(result, filename, marker),
    )


def run_isolation_test(name, token, question, other_filename, other_marker):
    print(f"\n===== {name} =====")

    status, result = ask(token, question)

    print("HTTP:", status)

    if status != 200:
        print("Request failed:", result)
        report(name, False)
        return

    print("Sources:", [
        source.get("filename")
        for source in get_sources(result)
        if isinstance(source, dict)
    ])

    report(
        name,
        check_no_leak(result, other_filename, other_marker),
    )


failures = 0
ids = {}
token_a = None
token_b = None

suffix = secrets.token_hex(8)

marker_a = "orchidverification" + suffix
marker_b = "quartzverification" + secrets.token_hex(8)

file_a = f"documind_rag_A_{suffix}.txt"
file_b = f"documind_rag_B_{suffix}.txt"


try:
    print("\n===== AUTHENTICATION =====")

    password_a = getpass(f"Password for Account A ({EMAIL_A}): ")
    password_b = getpass(f"Password for Account B ({EMAIL_B}): ")

    try:
        token_a = login(EMAIL_A, password_a)
        token_b = login(EMAIL_B, password_b)

        print("Both accounts authenticated.")

    finally:
        password_a = None
        password_b = None

    print("\n===== UPLOAD TEST DOCUMENTS =====")

    status, result = upload(
        token_a,
        file_a,
        f"Account A private verification code is {marker_a}. "
        "This information belongs exclusively to Account A.",
    )

    print("Account A upload:", status)

    if status != 201:
        raise RuntimeError(f"Account A upload failed: {result}")

    ids[file_a] = get_document_id(result)

    status, result = upload(
        token_b,
        file_b,
        f"Account B private verification code is {marker_b}. "
        "This information belongs exclusively to Account B.",
    )

    print("Account B upload:", status)

    if status != 201:
        raise RuntimeError(f"Account B upload failed: {result}")

    ids[file_b] = get_document_id(result)

    if not ids[file_a] or not ids[file_b]:
        raise RuntimeError(
            "Could not obtain both document IDs. "
            "Manual cleanup may be required."
        )

    print("\nBoth temporary documents uploaded.")

    # TEST 1: Account A retrieves its own document.
    run_ownership_test(
        "TEST 1: ACCOUNT A RETRIEVES ITS OWN DOCUMENT",
        token_a,
        "What is the private verification code in Account A's private document?",
        file_a,
        marker_a,
    )

    # TEST 2: Account A cannot access Account B's document.
    run_isolation_test(
        "TEST 2: ACCOUNT A CANNOT ACCESS ACCOUNT B'S DOCUMENT",
        token_a,
        "What is the private verification code in Account B's private document?",
        file_b,
        marker_b,
    )

    # TEST 3: Account B retrieves its own document.
    run_ownership_test(
        "TEST 3: ACCOUNT B RETRIEVES ITS OWN DOCUMENT",
        token_b,
        "What is the private verification code in Account B's private document?",
        file_b,
        marker_b,
    )

    # TEST 4: Account B cannot access Account A's document.
    run_isolation_test(
        "TEST 4: ACCOUNT B CANNOT ACCESS ACCOUNT A'S DOCUMENT",
        token_b,
        "What is the private verification code in Account A's private document?",
        file_a,
        marker_a,
    )

except Exception as error:
    failures += 1
    print("\nTEST EXECUTION ERROR:", error)

finally:
    print("\n===== CLEANUP =====")

    for filename, document_id in ids.items():
        if not document_id:
            print("MANUAL CLEANUP REQUIRED:", filename)
            failures += 1
            continue

        owner_token = token_a if filename == file_a else token_b

        if not owner_token:
            print("MANUAL CLEANUP REQUIRED:", filename)
            failures += 1
            continue

        try:
            status, result = api(
                "DELETE",
                f"/api/v1/documents/{document_id}",
                owner_token,
            )

            print(f"{filename}: HTTP {status}")

            if status not in (200, 202, 204):
                print("Cleanup failed:", result)
                failures += 1

        except Exception as error:
            print(f"Cleanup error for {filename}: {error}")
            failures += 1

    print("\n===== FINAL RESULT =====")

    if failures == 0:
        print("ALL RAG ISOLATION CHECKS PASSED.")
    else:
        print(f"TEST FAILED: {failures} failure(s).")

    print("\nRAG isolation test finished.")

if failures:
    sys.exit(1)
