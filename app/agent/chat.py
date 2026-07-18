from pydantic import BaseModel


class ChatRequest(BaseModel):
    query: str
    document_ids: list[str] | None = None  # scope to specific documents, or None = all


class SourceChunk(BaseModel):
    filename: str
    page_start: int
    page_end: int
    score: float


class WebSource(BaseModel):
    title: str
    url: str


class ChatResponse(BaseModel):
    answer: str
    route: str
    route_reasoning: str
    document_sources: list[SourceChunk]
    web_sources: list[WebSource]