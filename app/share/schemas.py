from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import Field, field_validator

from app.schemas import StrictModel

# "anyone": no sign-in, for general questions and documents.
# "signed": only people the customer's own system has signed in.
LinkAccess = Literal["anyone", "signed"]


class LinkLimits(StrictModel):
    messages_per_minute: int = Field(default=6, ge=1, le=60)
    messages_per_visitor_per_day: int = Field(default=50, ge=1, le=5000)
    # The ceiling on what one link can cost in a day, whoever uses it.
    messages_per_day: int = Field(default=300, ge=1, le=100000)
    files_per_visitor: int = Field(default=3, ge=1, le=50)


class LinkWrite(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    greeting: str = Field(default="Hello! How can I help you?", max_length=500)
    access: LinkAccess = "anyone"
    allow_uploads: bool = False
    enabled: bool = True
    expires_at: Optional[datetime] = None
    limits: LinkLimits = Field(default_factory=LinkLimits)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a name")
        return value.strip()


class LinkResponse(LinkWrite):
    link_id: str
    slug: str
    project_api_id: str
    messages_today: int = 0
    created_at: datetime
    updated_at: datetime


class LinkSecretResponse(StrictModel):
    link: LinkResponse
    # Returned when it is created or replaced, never again.
    signing_secret: str


class TestUser(StrictModel):
    id: str = Field(min_length=1, max_length=200)
    name: str = Field(default="", max_length=200)
    email: str = Field(default="", max_length=320)
    token: str = Field(default="", max_length=8000)


class SessionRequest(StrictModel):
    user_token: Optional[str] = Field(default=None, max_length=12000)


class PublicMessageRequest(StrictModel):
    message: str = Field(min_length=1, max_length=2000)
    new_conversation: bool = False

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Write a message")
        return value.strip()


class PublicSource(StrictModel):
    filename: str
    page: Optional[int] = None


class PublicMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime
    sources: List[PublicSource] = Field(default_factory=list)


class PublicChatState(StrictModel):
    # "unfinished": the last message got no answer and can be tried again.
    status: Literal["idle", "working", "awaiting_approval", "unfinished"]
    messages: List[PublicMessage] = Field(default_factory=list)


class PublicLinkInfo(StrictModel):
    name: str
    greeting: str
    access: LinkAccess
    allow_uploads: bool


class PublicSession(StrictModel):
    token: str
    expires_in: int
    user_name: str = ""


class OpenApiSource(StrictModel):
    """Exactly one of the two: the file's text, or an address to fetch it from."""

    text: Optional[str] = Field(default=None, max_length=5_000_000)
    url: Optional[str] = Field(default=None, max_length=2000)


class OpenApiImportRequest(OpenApiSource):
    selected: List[str] = Field(min_length=1, max_length=100)
    base_url: str = Field(min_length=1, max_length=2000)
    auth_header: Optional[str] = Field(default=None, max_length=100)
    auth_value: Optional[str] = Field(default=None, max_length=2000)
    user_bindings: Dict[str, str] = Field(default_factory=dict)
    approve_changes: bool = True


class ToolImportResult(StrictModel):
    created: List[str]
    skipped: List[Dict[str, Any]]
