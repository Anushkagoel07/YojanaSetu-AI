
import requests

API_URL = "https://translate.argosopentech.com/translate"

LANGUAGES = {"hi", "en", "mr"}


def translate_text(text: str, source: str, target: str):

    if not text or not text.strip():
        raise ValueError("Input text cannot be empty")

    source = source.lower()
    target = target.lower()

    if source not in LANGUAGES or target not in LANGUAGES:
        raise ValueError("Supported languages: hi, en and mr")

    if source == target:
        return text.strip()

    response = requests.post(
        API_URL,
        json={
            "q": text.strip(),
            "source": source,
            "target": target,
            "format": "text"
        },
        timeout=30
    )

    response.raise_for_status()
    return response.json()["translatedText"].strip()
