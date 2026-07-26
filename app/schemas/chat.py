from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str
    document_ids: list[str] | None = None  # scope to specific documents, or None = all
    session_id: str | None = Field(
        default=None,
        description="Continues an existing conversation. Omit to start a new one — "
        "the response returns a new session_id to reuse on your next request.",
    )
    user_id: str | None = Field(
        default=None,
        description="Identifies the person for long-term memory. Defaults to a "
        "single shared user if omitted (fine for local/single-user use).",
    )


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
    session_id: str