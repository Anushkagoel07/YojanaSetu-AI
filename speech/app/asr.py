
import onnx_asr

_models = {}

MODEL_PATHS = {
    "hi": "OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
    "mr": "OpenVoiceOS/ai4bharat-indicconformer-mr-onnx",
    "en": "whisper-base"
}


def get_model(language: str):
    language = language.lower()

    if language not in MODEL_PATHS:
        raise ValueError(
            "Unsupported language. Use 'hi', 'en' or 'mr'."
        )

    if language not in _models:
        print(f"Loading {language} ASR...")

        _models[language] = onnx_asr.load_model(
            MODEL_PATHS[language]
        )

        print(f"{language} ASR ready!")

    return _models[language]


def transcribe_audio(audio_path: str, language: str = "hi"):
    language = language.lower()

    model = get_model(language)

    if language == "en":
        text = model.recognize(
            audio_path,
            language="en"
        )
    else:
        text = model.recognize(audio_path)

    return {
        "text": text.strip(),
        "language": language
    }
