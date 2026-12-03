from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.services.document_service import ingest_file, list_documents, remove_document

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        return {
            "message": "Document uploaded and indexed successfully.",
            "document": ingest_file(file.filename or "uploaded-file", content),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document processing failed: {exc}") from exc


@router.get("")
def get_documents():
    return {"documents": list_documents()}


@router.delete("/{document_id}")
def delete_document(document_id: str):
    if not remove_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"message": "Document deleted successfully."}
