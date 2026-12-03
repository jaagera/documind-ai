from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    filename: str
    page: int | None = None
    excerpt: str
    distance: float | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
