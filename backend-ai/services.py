import os
import pytesseract
from PIL import Image
import io
import httpx
import json
from typing import List, Dict, Any

class OcrService:
    @staticmethod
    def initialize():
        # Defensive configuration block for Windows Tesseract binary
        default_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(default_path):
            pytesseract.pytesseract.tesseract_cmd = default_path
        else:
            # Let it fall back to default PATH or raise descriptive error if tesseract is run
            pass

    @classmethod
    async def extract_text(cls, image_bytes: bytes) -> str:
        cls.initialize()
        try:
            image = Image.open(io.BytesIO(image_bytes))
            # Convert palette/etc. modes to RGB/L for Tesseract compatibility
            if image.mode not in ('L', 'RGB'):
                image = image.convert('RGB')
            text = pytesseract.image_to_string(image)
            return text.strip()
        except pytesseract.TesseractNotFoundError as e:
            raise RuntimeError(
                "Tesseract system binary was not found at 'C:\\Program Files\\Tesseract-OCR\\tesseract.exe' "
                "or in the system PATH. Please check installation."
            ) from e
        except Exception as e:
            raise RuntimeError(f"Error during OCR extraction: {str(e)}") from e


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "phi3:mini"

class LlmService:
    @classmethod
    async def _query_ollama(cls, messages: List[Dict[str, str]], json_format: bool = False) -> str:
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.0
            }
        }
        if json_format:
            payload["format"] = "json"

        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                response = await client.post(OLLAMA_URL, json=payload)
                response.raise_for_status()
                res_data = response.json()
                return res_data["message"]["content"]
            except httpx.ConnectError:
                raise RuntimeError(
                    "Could not connect to the local Ollama instance on http://localhost:11434. "
                    "Please verify that Ollama is running (`ollama serve`)."
                )
            except Exception as e:
                raise RuntimeError(f"Ollama integration error: {str(e)}")

    @classmethod
    async def extract_timeline(cls, text: str) -> Dict[str, Any]:
        system_prompt = (
            "You are an AI assistant specialized in analyzing cybercrime and criminal incident reports. "
            "Extract a chronological timeline of events mentioned in the raw text. "
            "For each event, extract: the description, a sequential order index (starting from 1), and a timestamp guess (date/time or 'Unknown'). "
            "You must respond with valid JSON matching this schema:\n"
            "{\n"
            "  \"timeline\": [\n"
            "    { \"description\": \"string\", \"order_index\": 1, \"timestamp_guess\": \"string\" }\n"
            "  ]\n"
            "}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Raw Incident Text:\n{text}"}
        ]

        res_str = await cls._query_ollama(messages, json_format=True)
        try:
            return json.loads(res_str)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Failed to parse LLM timeline response as JSON: {res_str}") from e

    @classmethod
    async def match_legal_sections(cls, text: str) -> Dict[str, Any]:
        # Load local BNS sections database
        base_dir = os.path.dirname(os.path.abspath(__file__))
        json_path = os.path.join(base_dir, "data", "legal_sections.json")
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                legal_sections = json.load(f)
        except FileNotFoundError:
            raise RuntimeError(f"BNS legal sections database file not found at {json_path}")

        system_prompt = (
            "You are a legal expert specialized in Indian criminal law (Bharatiya Nyaya Sanhita - BNS). "
            f"Here is the database of BNS sections:\n{json.dumps(legal_sections, indent=2)}\n\n"
            "Analyze the user's raw incident description. Determine which BNS sections are relevant based on the statutory conditions. "
            "For each matching section, provide: the section_code, statutory_title, and a granular matching_reason explaining how the raw text meets the statutory conditions. "
            "Only return sections that genuinely match. "
            "You must respond with valid JSON matching this schema:\n"
            "{\n"
            "  \"matches\": [\n"
            "    { \"section_code\": \"string\", \"statutory_title\": \"string\", \"matching_reason\": \"string\" }\n"
            "  ]\n"
            "}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Raw Incident Text:\n{text}"}
        ]

        res_str = await cls._query_ollama(messages, json_format=True)
        try:
            return json.loads(res_str)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Failed to parse LLM BNS matching response as JSON: {res_str}") from e

    @classmethod
    async def chat_ask(cls, raw_text: str, question: str, history: List[Dict[str, str]]) -> str:
        system_prompt = (
            "You are an investigative assistant reviewing an incident file. "
            "Use the provided incident raw text as your ground truth context to answer the officer's questions. "
            "Keep answers factual, objective, and specific to the incident details. "
            "Do not assume details that are not in the raw text. "
            "All processes are running 100% locally on an air-gapped system. "
            f"\n\nHere is the Incident Context:\n{raw_text}"
        )

        messages = [{"role": "system", "content": system_prompt}]
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": question})

        return await cls._query_ollama(messages, json_format=False)
