
import { SupportedLanguageCode } from "../types/api";

export type SpeechErrorCode =
  | "unsupported"
  | "permission-denied"
  | "no-speech"
  | "audio-capture"
  | "network"
  | "aborted"
  | "unknown";

export interface SpeechStartOptions {
  language: SupportedLanguageCode;
  onInterimResult?: (transcript: string) => void;
  onFinalResult: (transcript: string) => void;
  onError: (code: SpeechErrorCode) => void;
  onEnd: () => void;
}

export interface SpeechRecognizerAdapter {
  isSupported(): boolean;
  start(options: SpeechStartOptions): void;
  stop(): void;
}

const SPEECH_API_URL = "http://127.0.0.1:8001";

export class WebSpeechRecognitionAdapter
  implements SpeechRecognizerAdapter {

  private recorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  private chunks: Blob[] = [];
  private options: SpeechStartOptions | null = null;
  private isListening = false;
  private session = 0;

  public isSupported(): boolean {
    return (
      typeof navigator !== "undefined" &&
      !!navigator.mediaDevices?.getUserMedia &&
      typeof MediaRecorder !== "undefined"
    );
  }

  public start(options: SpeechStartOptions): void {
    this.cleanup();

    const currentSession = ++this.session;
    this.options = options;
    this.chunks = [];

    void this.startRecording(options, currentSession);
  }

  private async startRecording(
    options: SpeechStartOptions,
    currentSession: number
  ): Promise<void> {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      if (currentSession !== this.session) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }

      this.stream = stream;

      const mimeTypes = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/mp4",
      ];

      const mimeType = mimeTypes.find(type =>
        MediaRecorder.isTypeSupported(type)
      );

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      this.recorder = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          this.chunks.push(event.data);
        }
      };

      recorder.onerror = (event) => {
        console.error("[RECORDER ERROR]", event);
        options.onError("audio-capture");
        this.finish();
      };

      recorder.onstop = () => {
        void this.uploadRecording(options, recorder, currentSession);
      };

      recorder.start();

      this.isListening = true;

      console.log("[VOICE] Recording started:", recorder.mimeType);

    } catch (error) {
      console.error("[MICROPHONE START ERROR]", error);

      if (currentSession !== this.session) return;

      const errorName =
        error instanceof DOMException ? error.name : "";

      if (
        errorName === "NotAllowedError" ||
        errorName === "SecurityError"
      ) {
        options.onError("permission-denied");
      } else if (
        errorName === "NotFoundError" ||
        errorName === "NotReadableError" ||
        errorName === "OverconstrainedError"
      ) {
        options.onError("audio-capture");
      } else {
        options.onError("unknown");
      }

      this.finish();
    }
  }

  private async uploadRecording(
    options: SpeechStartOptions,
    recorder: MediaRecorder,
    currentSession: number
  ): Promise<void> {
    try {
      if (currentSession !== this.session) return;

      const blob = new Blob(this.chunks, {
        type: recorder.mimeType || "audio/webm",
      });

      if (!blob.size) {
        options.onError("no-speech");
        return;
      }

      const extension = recorder.mimeType.includes("mp4")
        ? "mp4"
        : "webm";

      const formData = new FormData();

      formData.append(
        "file",
        blob,
        `recording.${extension}`
      );

      formData.append("language", options.language);

      console.log("[VOICE] Uploading audio:", {
        size: blob.size,
        type: blob.type,
        language: options.language,
      });

      const response = await fetch(
        `${SPEECH_API_URL}/api/speech/transcribe`,
        {
          method: "POST",
          body: formData,
        }
      );

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));

        console.error("[ASR API ERROR]", errorData);

        if (response.status === 422) {
          options.onError("no-speech");
        } else {
          options.onError("unknown");
        }

        return;
      }

      const result = await response.json();

      if (currentSession !== this.session) return;

      const transcript = String(result.text || "").trim();

      if (!transcript) {
        options.onError("no-speech");
        return;
      }

      console.log("[VOICE] Transcription:", transcript);

      options.onFinalResult(transcript);

    } catch (error) {
      console.error("[ASR UPLOAD ERROR]", error);
      options.onError("network");

    } finally {
      if (currentSession === this.session) {
        this.finish();
      }
    }
  }

 public stop(): void {
  const recorder = this.recorder;

  if (recorder && recorder.state !== "inactive") {
    recorder.stop();
  } else if (this.isListening) {
    this.session++;
    this.finish();
  }
}

  private finish(): void {
    this.isListening = false;

    this.stream?.getTracks().forEach(track => track.stop());

    this.stream = null;
    this.recorder = null;
    this.chunks = [];

    this.options?.onEnd();
    this.options = null;
  }

  private cleanup(): void {
    this.session++;

    if (this.recorder) {
      this.recorder.onstop = null;
      this.recorder.onerror = null;

      if (this.recorder.state !== "inactive") {
        this.recorder.stop();
      }
    }

    this.stream?.getTracks().forEach(track => track.stop());

    this.recorder = null;
    this.stream = null;
    this.chunks = [];
    this.options = null;
    this.isListening = false;
  }
}

export const speechRecognizer: SpeechRecognizerAdapter =
  new WebSpeechRecognitionAdapter();
