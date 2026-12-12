
from fastapi import (
    FastAPI, UploadFile, File, Form,
    HTTPException, Response
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile
import os
import base64
import subprocess
import shutil

from app.asr import transcribe_audio
from app.translator import translate_text
from app.tts import synthesize_speech


SUPPORTED_LANGUAGES = ["hi", "en", "mr"]


app = FastAPI(title="Regional Language Speech API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranslationRequest(BaseModel):
    text: str
    source_language: str
    target_language: str


class SpeechRequest(BaseModel):
    text: str
    language: str = "hi"


@app.get("/")
def home():
    return {"message": "Regional Language Speech API is running!"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "supported_languages": SUPPORTED_LANGUAGES
    }



@app.post("/api/speech/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(...)
):
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail="Language must be hi, en or mr"
        )

    extension = os.path.splitext(file.filename or "")[1].lower()

    allowed_formats = [
        ".wav", ".mp3", ".m4a", ".webm", ".mp4", ".ogg"
    ]

    if extension not in allowed_formats:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format"
        )

    if not shutil.which("ffmpeg"):
        raise HTTPException(
            status_code=500,
            detail="FFmpeg is not installed or not available in PATH"
        )

    input_path = None
    wav_path = None

    try:
        audio_data = await file.read()

        if not audio_data:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio is empty"
            )

        if len(audio_data) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Audio file must be under 10 MB"
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp:
            temp.write(audio_data)
            input_path = temp.name

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        ) as temp:
            wav_path = temp.name

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", input_path,
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                wav_path
            ],
            check=True,
            capture_output=True,
            text=True
        )

        result = transcribe_audio(wav_path, language)

        return result

    except HTTPException:
        raise

    except subprocess.CalledProcessError as e:
        print("FFMPEG ERROR:", e.stderr)

        raise HTTPException(
            status_code=400,
            detail="Could not decode uploaded audio"
        )

    except Exception as e:
        print("TRANSCRIPTION ERROR:", repr(e))

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        for path in (input_path, wav_path):
            if path and os.path.exists(path):
                os.remove(path)

@app.post("/api/speech/translate")
def translate(request: TranslationRequest):

    try:
        result = translate_text(
            request.text,
            request.source_language,
            request.target_language
        )

        return {
            "original_text": request.text,
            "translated_text": result,
            "source_language": request.source_language,
            "target_language": request.target_language
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/speech/synthesize")
def synthesize(request: SpeechRequest):

    try:
        audio = synthesize_speech(
            request.text,
            request.language
        )

        return Response(
            content=audio,
            media_type="audio/wav",
            headers={
                "Content-Disposition":
                'attachment; filename="speech_output.wav"'
            }
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/speech/process")
async def process_speech(
    file: UploadFile = File(...),
    language: str = Form(...),
    target_language: str = Form(...)
):

    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail="Source language must be hi, en or mr"
        )

    if target_language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail="Target language must be hi, en or mr"
        )

    extension = os.path.splitext(file.filename or "")[1].lower()

    if extension not in [".wav", ".mp3", ".m4a"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format"
        )

    temp_path = None

    try:
        audio_data = await file.read()

        if not audio_data:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio is empty"
            )

        if len(audio_data) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Audio file must be under 10 MB"
            )

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=extension
        ) as temp:
            temp.write(audio_data)
            temp_path = temp.name

        # 1. Speech recognition
        asr_result = transcribe_audio(
            temp_path,
            language
        )

        recognized_text = asr_result["text"]

        if not recognized_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No speech could be recognized"
            )

        # 2. Translate to selected target language
        translated_text = translate_text(
            recognized_text,
            language,
            target_language
        )

        # 3. Generate target-language audio
        audio_output = synthesize_speech(
            translated_text,
            target_language
        )

        audio_base64 = base64.b64encode(
            audio_output
        ).decode("utf-8")

        return {
            "detected_language": language,
            "recognized_text": recognized_text,
            "translated_text": translated_text,
            "response_language": target_language,
            "audio_base64": audio_base64,
            "audio_format": "wav"
        }

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
