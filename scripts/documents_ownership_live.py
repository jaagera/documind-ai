
import json
import secrets
import sys
import urllib.parse
import urllib.request
import urllib.error
from getpass import getpass


BASE = "https://documind-ai-l8uy.onrender.com"
TIMEOUT = 120

EMAIL_A = input(
    "Account A email [agerajacobsamuel@gmail.com]: "
).strip() or "agerajacobsamuel@gmail.com"

EMAIL_B = input(
    "Account B email [realmanyarisky@gmail.com]: "
).strip() or "realmanyarisky@gmail.com"


def api(method, path, token=None, body=None, content_type=None):
    headers = {"Accept": "application/json"}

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
        with urllib.request.urlopen(
            request,
            timeout=TIMEOUT,
        ) as response:
            raw = response.read().decode("utf-8")

            try:
                result = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                result = {"detail": raw}

            return response.status, result

    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8")

        try:
            result = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            result = {"detail": raw}

        return error.code, result


def login(email, password):
    body = urllib.parse.urlencode({
        "username": email,
        "password": password,
    }).encode()

    status, result = api(
        "POST",
        "/api/v1/auth/login",
        body=body,
        content_type="application/x-www-form-urlencoded",
    )

    if status != 200 or not isinstance(result, dict):
        raise RuntimeError(
            f"Login failed for {email}: HTTP {status}: {result}"
        )

    token = result.get("access_token")

    if not token:
        raise RuntimeError("Login response contained no access token.")

    return token


def upload(token, filename, content):
    boundary = "----DocuMindOwnership" + secrets.token_hex(8)

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    ).encode() + content.encode("utf-8") + (
        f"\r\n--{boundary}--\r\n"
    ).encode()

    return api(
        "POST",
        "/api/v1/documents/upload",
        token,
        body,
        f"multipart/form-data; boundary={boundary}",
    )


def get_documents(token):
    return api("GET", "/api/v1/documents", token)


def delete_document(token, document_id):
    return api(
        "DELETE",
        f"/api/v1/documents/{document_id}",
        token,
    )


def contains_filename(result, filename):
    if not isinstance(result, dict):
        return False

    documents = result.get("documents", [])

    if not isinstance(documents, list):
        return False

    return any(
        isinstance(document, dict)
        and document.get("filename") == filename
        for document in documents
    )


def report(description, passed):
    print(
        f"{'PASS' if passed else 'FAIL'}: {description}"
    )
    return passed


def main():
    token_a = None
    document_id = None
    filename = None

    failures = 0
    owner_deleted = False

    try:
        print("\n========== AUTHENTICATION ==========")

        token_a = login(
            EMAIL_A,
            getpass("Account A password: "),
        )

        token_b = login(
            EMAIL_B,
            getpass("Account B password: "),
        )

        print("Both accounts authenticated successfully.")

        suffix = secrets.token_hex(6)
        filename = f"documind_ownership_test_{suffix}.txt"

        content = (
            "Temporary DocuMind ownership verification document.\n"
            f"Unique marker: OWNERSHIP-{suffix}.\n"
            "This document belongs exclusively to Account A."
        )

        print("\n========== ACCOUNT A UPLOAD ==========")

        status, result = upload(
            token_a,
            filename,
            content,
        )

        print(f"Upload HTTP: {status}")

        if status != 201:
            raise RuntimeError(
                f"Temporary document upload failed: {result}"
            )

        document = (
            result.get("document", {})
            if isinstance(result, dict)
            else {}
        )

        if isinstance(document, dict):
            document_id = (
                document.get("id")
                or document.get("document_id")
            )

        if not document_id:
            raise RuntimeError(
                "Upload succeeded but no document ID was returned. "
                "Manual cleanup may be required."
            )

        print("Temporary document uploaded successfully.")

        print("\n========== TEST 1: OWNER ACCESS ==========")

        status_a, result_a = get_documents(token_a)

        passed = (
            status_a == 200
            and contains_filename(result_a, filename)
        )

        if not report(
            "Account A can see its own document",
            passed,
        ):
            failures += 1

        print("\n========== TEST 2: CROSS-ACCOUNT LIST ISOLATION ==========")

        status_b, result_b = get_documents(token_b)

        passed = (
            status_b == 200
            and not contains_filename(result_b, filename)
        )

        if not report(
            "Account B cannot see Account A's document",
            passed,
        ):
            failures += 1

        print("\n========== TEST 3: CROSS-ACCOUNT DELETE PROTECTION ==========")

        delete_status, delete_result = delete_document(
            token_b,
            document_id,
        )

        print(f"Account B delete HTTP: {delete_status}")

        passed = delete_status == 404

        if not report(
            "Account B receives HTTP 404 when deleting Account A's document",
            passed,
        ):
            failures += 1
            print("Response:", delete_result)

        print("\n========== TEST 4: OWNER DOCUMENT PRESERVATION ==========")

        status_a, result_a = get_documents(token_a)

        passed = (
            status_a == 200
            and contains_filename(result_a, filename)
        )

        if not report(
            "Account A's document remains after Account B's deletion attempt",
            passed,
        ):
            failures += 1

        print("\n========== TEST 5: OWNER DELETE ==========")

        owner_status, owner_result = delete_document(
            token_a,
            document_id,
        )

        print(f"Account A delete HTTP: {owner_status}")

        owner_deleted = owner_status == 200

        if not report(
            "Account A can delete its own document",
            owner_deleted,
        ):
            failures += 1
            print("Response:", owner_result)

        print("\n========== TEST 6: FINAL VERIFICATION ==========")

        status_a, result_a = get_documents(token_a)

        passed = (
            status_a == 200
            and not contains_filename(result_a, filename)
        )

        if not report(
            "Deleted document is absent from Account A's list",
            passed,
        ):
            failures += 1

    except Exception as error:
        failures += 1
        print(f"\nTEST ERROR: {error}")

    finally:
        if document_id and token_a and not owner_deleted:
            print("\n========== SAFETY CLEANUP ==========")

            try:
                cleanup_status, cleanup_result = delete_document(
                    token_a,
                    document_id,
                )

                if cleanup_status in (200, 404):
                    print(
                        "PASS: Temporary document deleted "
                        "or already absent."
                    )
                else:
                    failures += 1
                    print(
                        f"FAIL: Cleanup HTTP {cleanup_status}: "
                        f"{cleanup_result}"
                    )

            except Exception as error:
                failures += 1
                print(f"FAIL: Cleanup error: {error}")

        elif document_id and not token_a:
            failures += 1
            print(
                "WARNING: Temporary document may remain. "
                "Owner authentication is unavailable."
            )

    print("\n========== FINAL RESULT ==========")

    if failures == 0:
        print("ALL DOCUMENT OWNERSHIP CHECKS PASSED.")
        return 0

    print(f"FAILED: {failures} check(s) or cleanup operation(s).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
