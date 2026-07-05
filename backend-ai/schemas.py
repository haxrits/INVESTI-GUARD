from pydantic import BaseModel
from typing import List, Dict, Any

class OCRResponse(BaseModel):
    raw_text: str

class IncidentItem(BaseModel):
    description: str
    order_index: int
    timestamp_guess: str

class IncidentTimelineResponse(BaseModel):
    timeline: List[IncidentItem]

class LegalMatchItem(BaseModel):
    section_code: str
    statutory_title: str
    matching_reason: str

class LegalMatchResponse(BaseModel):
    matches: List[LegalMatchItem]

class ChatRequest(BaseModel):
    raw_text: str
    question: str
    history: List[Dict[str, str]]

class ChatResponse(BaseModel):
    reply: str
