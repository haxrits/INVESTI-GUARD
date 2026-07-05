from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from schemas import (
    OCRResponse,
    IncidentTimelineResponse,
    LegalMatchResponse,
    ChatRequest,
    ChatResponse
)
from services import OcrService, LlmService

app = FastAPI(
    title="Cyber Cell AI & Extraction API",
    description="Stateless local AI and text extraction engine (Milestone 1)",
    version="1.0.0"
)

# CORS configuration to allow local integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/ocr/extract", response_model=OCRResponse)
async def ocr_extract(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        text = await OcrService.extract_text(contents)
        return OCRResponse(raw_text=text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/incidents/extract", response_model=IncidentTimelineResponse)
async def incidents_extract(request: Request):
    try:
        body_bytes = await request.body()
        body_text = body_bytes.decode("utf-8")
        if not body_text.strip():
            raise HTTPException(status_code=400, detail="Empty text body received")
            
        timeline_data = await LlmService.extract_timeline(body_text)
        return IncidentTimelineResponse(**timeline_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/legal-sections/match", response_model=LegalMatchResponse)
async def legal_sections_match(request: Request):
    try:
        body_bytes = await request.body()
        body_text = body_bytes.decode("utf-8")
        if not body_text.strip():
            raise HTTPException(status_code=400, detail="Empty text body received")
            
        match_data = await LlmService.match_legal_sections(body_text)
        return LegalMatchResponse(**match_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/ask", response_model=ChatResponse)
async def chat_ask(request: ChatRequest):
    try:
        reply = await LlmService.chat_ask(
            raw_text=request.raw_text,
            question=request.question,
            history=request.history
        )
        return ChatResponse(reply=reply)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
