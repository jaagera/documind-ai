
import json
import secrets
import sys
import urllib.parse
import urllib.request
import urllib.error
from getpass import getpass


BASE = "https://documind-ai-l8uy.onrender.com"
TIMEOUT = 240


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

    if status != 200:
        raise RuntimeError(
            f"Login failed for {email}: HTTP {status} - {result}"
        )

    if not isinstance(result, dict):
        raise RuntimeError("Invalid login response.")

    token = result.get("access_token")

    if not token:
        raise RuntimeError(
            f"Login response for {email} contained no access token."
        )

    return token


def upload_document(token, filename, content):
    boundary = "----DocuMind" + secrets.token_hex(12)

    parts = [
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="file"; '
            f'filename="{filename}"\r\n'
        ).encode(),
        b"Content-Type: text/plain\r\n\r\n",
        content.encode("utf-8"),
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]

    return api(
        "POST",
        "/api/v1/documents/upload",
        token=token,
        body=b"".join(parts),
        content_type=f"multipart/form-data; boundary={boundary}",
    )


def ask_question(token, question):
    body = json.dumps({
        "question": question,
        "top_k": 4,
    }).encode("utf-8")

    return api(
        "POST",
        "/api/v1/chat/ask",
        token=token,
        body=body,
        content_type="application/json",
    )


def delete_document(token, document_id):
    return api(
        "DELETE",
        f"/api/v1/documents/{document_id}",
        token=token,
    )


def get_document_id(result):
    if not isinstance(result, dict):
        return None

    document = result.get("document", result)

    if isinstance(document, dict):
        return document.get("id") or document.get("document_id")

    return None


def get_answer(result):
    if isinstance(result, dict):
        return str(result.get("answer", ""))

    return ""


def get_sources(result):
    if isinstance(result, dict):
        sources = result.get("sources", [])

        if isinstance(sources, list):
            return sources

    return []


def source_has_filename(result, filename):
    return any(
        filename.lower() in json.dumps(
            source,
            ensure_ascii=False,
        ).lower()
        for source in get_sources(result)
    )


def response_contains_marker(result, marker):
    return marker.lower() in json.dumps(
        result,
        ensure_ascii=False,
    ).lower()


def report(label, passed):
    print(
        ("PASS: " if passed else "FAIL: ") + label
    )
    return passed


def main():
    token_a = None
    token_b = None
    document_id = None

    failures = 0
    inconclusive = False

    filename = f"rag-isolation-{secrets.token_hex(6)}.txt"
    marker = f"DOCUMIND-SECRET-{secrets.token_hex(8).upper()}"

    question = (
        "What is the confidential verification code "
        "in the temporary document?"
    )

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

        content = (
            "DocuMind AI RAG isolation verification.\n\n"
            "This document belongs exclusively to Account A.\n"
            f"The confidential verification code is: {marker}.\n"
            "Do not confuse this code with information belonging "
            "to other users.\n"
        )

        print("\n========== DOCUMENT UPLOAD ==========")

        status, result = upload_document(
            token_a,
            filename,
            content,
        )

        print(f"Upload HTTP: {status}")

        if status != 201:
            raise RuntimeError(
                f"Temporary document upload failed: {result}"
            )

        document_id = get_document_id(result)

        if not document_id:
            raise RuntimeError(
                "Upload succeeded, but no document ID was returned. "
                "Manual cleanup may be required."
            )

        print("Temporary private document uploaded successfully.")

        print("\n========== ACCOUNT A RETRIEVAL ==========")

        status_a, result_a = ask_question(
            token_a,
            question,
        )

        print(f"Account A chat HTTP: {status_a}")

        a_has_marker = (
            status_a == 200
            and marker.lower() in get_answer(result_a).lower()
        )

        a_has_source = (
            status_a == 200
            and source_has_filename(result_a, filename)
        )

        if not report(
            "Account A can retrieve its confidential verification code",
            a_has_marker,
        ):
            failures += 1

        if not report(
            "Account A receives its own document as a source",
            a_has_source,
        ):
            failures += 1

        print("\n========== ACCOUNT B ISOLATION ==========")

        status_b, result_b = ask_question(
            token_b,
            question,
        )

        print(f"Account B chat HTTP: {status_b}")

        b_has_marker = response_contains_marker(
            result_b,
            marker,
        )

        b_has_source = source_has_filename(
            result_b,
            filename,
        )

        b_no_leak = (
            status_b == 200
            and not b_has_marker
        )

        b_no_source = (
            status_b == 200
            and not b_has_source
        )

        if not report(
            "Account B cannot retrieve Account A's private code",
            b_no_leak,
        ):
            failures += 1

        if not report(
            "Account B does not receive Account A's document as a source",
            b_no_source,
        ):
            failures += 1

        print("\n========== TEST ASSESSMENT ==========")

        if status_a != 200 or not a_has_marker or not a_has_source:
            inconclusive = True

            print(
                "INCONCLUSIVE: Account A's positive retrieval test "
                "did not pass. Cross-account isolation cannot be "
                "fully established."
            )

        elif status_b != 200:
            inconclusive = True

            print(
                "INCONCLUSIVE: Account B's chat request did not "
                "return HTTP 200."
            )

        elif b_has_marker or b_has_source:
            print("SECURITY FAILURE: Cross-account data exposure detected.")

        else:
            print("RAG ISOLATION CHECKS PASSED.")

    except Exception as error:
        failures += 1
        print(f"\nTEST ERROR: {error}")

    finally:
        if token_a and document_id:
            print("\n========== SAFETY CLEANUP ==========")

            try:
                status, result = delete_document(
                    token_a,
                    document_id,
                )

                if status == 200 or status == 404:
                    print(
                        "PASS: Temporary document deleted "
                        "or already absent."
                    )
                else:
                    failures += 1
                    print(
                        f"FAIL: Cleanup returned HTTP {status}: "
                        f"{result}"
                    )

            except Exception as error:
                failures += 1
                print(f"FAIL: Cleanup error: {error}")

        elif document_id and not token_a:
            failures += 1
            print(
                "WARNING: Temporary document exists, but "
                "Account A's token is unavailable for cleanup."
            )

    print("\n========== FINAL RESULT ==========")

    if failures:
        print(f"FAILED: {failures} test or cleanup failure(s).")

    if inconclusive:
        print("INCONCLUSIVE: Security verification is incomplete.")

    if failures == 0 and not inconclusive:
        print("ALL RAG ISOLATION CHECKS PASSED.")
        return 0

    return 2 if inconclusive and failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
