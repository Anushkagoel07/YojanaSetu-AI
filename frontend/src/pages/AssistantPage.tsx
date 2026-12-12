import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Loader2,
  Mic,
  MicOff,
  RotateCcw,
  Send,
  Trash2,
} from "lucide-react";
import { useLanguage } from "../context/LanguageContext";
import { EXAMPLE_QUESTIONS } from "../i18n/translations";
import {
  ApiClientError,
  submitFeedback,
  submitQuery,
} from "../services/apiClient";
import { buildDemoResponse } from "../services/demoResponses";
import {
  SpeechErrorCode,
  speechRecognizer,
} from "../services/speechRecognition";
import {
  ChatMessage,
  FeedbackCategory,
  SupportedLanguageCode,
} from "../types/api";
import { LanguageSelector } from "../components/LanguageSelector";
import { SchemeAnswerCard } from "../components/SchemeAnswerCard";
import { PlainBookIcon } from "../components/CivicIcons";

interface AssistantPageProps {
  initialPrefillQuery?: string | null;
  onConsumePrefill?: () => void;
}

function createId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `msg-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export const AssistantPage: React.FC<AssistantPageProps> = ({
  initialPrefillQuery,
  onConsumePrefill,
}) => {
  const {
    language,
    t,
    maxQueryLength,
    feedbackEnabled,
  } = useLanguage();

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputText, setInputText] = useState("");
  const [interimSpeech, setInterimSpeech] = useState("");
  const [isListening, setIsListening] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [inputError, setInputError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const sessionIdRef = useRef<string>(createId());
  const baseTextBeforeSpeechRef = useRef<string>("");
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  const speechSupported = speechRecognizer.isSupported();
  const exampleQuestions = EXAMPLE_QUESTIONS[language];

  useEffect(() => {
    if (initialPrefillQuery && initialPrefillQuery.trim()) {
      setInputText(initialPrefillQuery.trim());
      onConsumePrefill?.();
      inputRef.current?.focus();
    }
  }, [initialPrefillQuery, onConsumePrefill]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSubmitting]);

  useEffect(() => {
    return () => {
      speechRecognizer.stop();
    };
  }, []);

  const mapSpeechErrorMessage = (code: SpeechErrorCode): string => {
    switch (code) {
      case "unsupported":
        return t.assistant.micUnsupported;
      case "permission-denied":
        return t.assistant.micPermissionDenied;
      case "no-speech":
        return t.assistant.micNoSpeech;
      case "audio-capture":
        return "Microphone device unavailable. Check your microphone.";
      case "network":
        return "Could not connect to Speech API. Check port 8001.";
      default:
        return t.assistant.micGenericError;
    }
  };

  const handleToggleVoice = () => {
    setVoiceError(null);
    setInputError(null);

    if (!speechSupported) {
      setVoiceError(t.assistant.micUnsupported);
      return;
    }

    if (isListening) {
      speechRecognizer.stop();
      setIsListening(false);
      setInterimSpeech("");
      return;
    }

    baseTextBeforeSpeechRef.current = inputText.trim();
    setInterimSpeech("");
    setIsListening(true);

    speechRecognizer.start({
      language,
      onInterimResult: (interim) => {
        setInterimSpeech(interim);
      },
      onFinalResult: (finalTranscript) => {
        const prefix = baseTextBeforeSpeechRef.current;
        const combined = prefix
          ? `${prefix} ${finalTranscript}`
          : finalTranscript;
        setInputText(combined.slice(0, maxQueryLength));
        setInterimSpeech("");
        inputRef.current?.focus();
      },
      onError: (code) => {
        if (code !== "aborted") {
          setVoiceError(mapSpeechErrorMessage(code));
        }
        setIsListening(false);
        setInterimSpeech("");
      },
      onEnd: () => {
        setIsListening(false);
        setInterimSpeech("");
      },
    });
  };

  const handleSendQuery = async (overrideText?: string) => {
    const queryToSend = (overrideText ?? inputText).trim();
    setInputError(null);
    setVoiceError(null);

    if (isListening) {
      speechRecognizer.stop();
      setIsListening(false);
    }

    if (!queryToSend) {
      setInputError(t.assistant.emptyQueryError);
      return;
    }

    if (queryToSend.length > maxQueryLength) {
      setInputError(
        `${t.assistant.queryTooLongError} (${queryToSend.length}/${maxQueryLength})`
      );
      return;
    }

    const userMessage: ChatMessage = {
      id: createId(),
      role: "user",
      language,
      text: queryToSend,
      timestamp: new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
    };

    setMessages((prev) => [...prev, userMessage]);
    if (!overrideText) {
      setInputText("");
    }
    setIsSubmitting(true);

    try {
      const { data, requestId } = await submitQuery({
        query: queryToSend,
        language,
        session_id: sessionIdRef.current,
        metadata: {
          channel: "web",
          domain: "government_schemes",
        },
      });

      const trimmedAnswer = (data.answer ?? "").trim();

      if (!data.success || !trimmedAnswer) {
        const errorCode =
          typeof data.error === "object" && data.error !== null
            ? data.error.code
            : "UNAVAILABLE_INFORMATION";
        const errorMessage =
          typeof data.error === "object" && data.error !== null
            ? data.error.message
            : typeof data.error === "string" && data.error.trim()
              ? data.error
              : "Verified scheme information is currently unavailable for this query. Please check official government portals.";

        const unavailableMsg: ChatMessage = {
          id: createId(),
          role: "assistant",
          language,
          text: "",
          queryText: queryToSend,
          requestId,
          timestamp: new Date().toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
          }),
          error: {
            code: errorCode,
            message: errorMessage,
            canRetry: true,
          },
        };
        setMessages((prev) => [...prev, unavailableMsg]);
        return;
      }

      const isPlaceholder =
        data.is_mock &&
        trimmedAnswer.toLowerCase() ===
          "response will be provided by the integrated ai module";

      const assistantMessage: ChatMessage = {
        id: createId(),
        role: "assistant",
        language,
        text: trimmedAnswer,
        queryText: queryToSend,
        requestId,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
        response: data,
        origin: isPlaceholder ? "backend-placeholder" : "live-ai",
        feedbackState: {
          submitted: false,
          helpful: null,
          submitting: false,
        },
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      if (err instanceof ApiClientError && err.isNetworkError) {
        // Backend is unavailable: use clearly labelled temporary demo data for UI demonstration
        const demoPayload = buildDemoResponse(queryToSend, language);
        const demoMessage: ChatMessage = {
          id: createId(),
          role: "assistant",
          language,
          text: demoPayload.answer ?? "",
          queryText: queryToSend,
          timestamp: new Date().toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
          }),
          response: demoPayload,
          origin: "offline-demo",
          feedbackState: {
            submitted: false,
            helpful: null,
            submitting: false,
          },
        };
        setMessages((prev) => [...prev, demoMessage]);
      } else {
        const apiError = err as ApiClientError;
        const errorMessage: ChatMessage = {
          id: createId(),
          role: "assistant",
          language,
          text: "",
          queryText: queryToSend,
          timestamp: new Date().toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
          }),
          error: {
            code: apiError.code || "API_ERROR",
            message:
              apiError.message ||
              "Unable to process your question right now. Please try again.",
            canRetry: true,
          },
        };
        setMessages((prev) => [...prev, errorMessage]);
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleLoadDemoPreview = (
    messageId: string,
    queryText: string,
    lang: SupportedLanguageCode
  ) => {
    const demoPayload = buildDemoResponse(queryText, lang);
    setMessages((prev) =>
      prev.map((msg) =>
        msg.id === messageId
          ? {
              ...msg,
              response: demoPayload,
              text: demoPayload.answer ?? "",
              origin: "offline-demo",
            }
          : msg
      )
    );
  };

  const handleSubmitFeedback = async (
    messageId: string,
    helpful: boolean,
    category?: FeedbackCategory,
    comment?: string
  ) => {
    const targetMsg = messages.find((m) => m.id === messageId);
    if (!targetMsg) return;

    setMessages((prev) =>
      prev.map((m) =>
        m.id === messageId
          ? {
              ...m,
              feedbackState: {
                submitted: false,
                helpful: null,
                submitting: true,
              },
            }
          : m
      )
    );

    try {
      const res = await submitFeedback({
        query: targetMsg.queryText || "Government scheme inquiry",
        language: targetMsg.language,
        rating: helpful ? 5 : 1,
        helpful,
        answer: targetMsg.response?.answer || undefined,
        query_id: targetMsg.requestId || undefined,
        category: category || undefined,
        comment: comment || undefined,
      });

      setMessages((prev) =>
        prev.map((m) =>
          m.id === messageId
            ? {
                ...m,
                feedbackState: {
                  submitted: true,
                  helpful,
                  submitting: false,
                  feedbackId: res.feedback_id,
                },
              }
            : m
        )
      );
    } catch (err) {
      if (err instanceof ApiClientError && err.isNetworkError) {
        // Gracefully acknowledge in demo mode if backend is offline
        setMessages((prev) =>
          prev.map((m) =>
            m.id === messageId
              ? {
                  ...m,
                  feedbackState: {
                    submitted: true,
                    helpful,
                    submitting: false,
                  },
                }
              : m
          )
        );
      } else {
        const apiError = err as ApiClientError;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === messageId
              ? {
                  ...m,
                  feedbackState: {
                    submitted: false,
                    helpful: null,
                    submitting: false,
                    errorMessage: apiError.message,
                  },
                }
              : m
          )
        );
      }
    }
  };

  const handleClearChat = () => {
    speechRecognizer.stop();
    setIsListening(false);
    setInterimSpeech("");
    setMessages([]);
    setInputError(null);
    setVoiceError(null);
    sessionIdRef.current = createId();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!isSubmitting) {
        void handleSendQuery();
      }
    }
  };

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col px-3 py-4 sm:px-6 sm:py-6">
      {/* Assistant Header Bar */}
      <div className="civic-card p-3.5 sm:p-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          <img
            src="/assets/logo-symbol.svg"
            alt=""
            aria-hidden="true"
            className="h-9 w-9 shrink-0"
          />
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-base sm:text-lg font-bold text-navy-950">
                {t.assistant.title}
              </h1>
            </div>
            <p className="text-xs sm:text-sm text-civic-secondary">
              {t.assistant.subtitle}
            </p>
          </div>
        </div>

        <div className="flex items-center justify-between sm:justify-end gap-2.5">
          <LanguageSelector variant="segmented" />
          {messages.length > 0 && (
            <button
              type="button"
              onClick={handleClearChat}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-md border border-civic-border bg-white px-3 py-1.5 text-xs font-semibold text-civic-secondary hover:bg-civic-muted hover:text-navy-900"
              title={t.assistant.clearChat}
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">{t.assistant.clearChat}</span>
            </button>
          )}
        </div>
      </div>

      {/* Conversation Area */}
      <div className="mt-4 flex-1 space-y-5 pb-4">
        {/* Welcome Card & Example Question Chips */}
        {messages.length === 0 && (
          <div className="civic-card p-5 sm:p-7 space-y-6 bg-white">
            <div className="flex items-start gap-3">
              <PlainBookIcon className="h-7 w-7 shrink-0 mt-0.5" />
              <div>
                <h2 className="text-lg sm:text-xl font-bold text-navy-950">
                  {t.assistant.welcomeTitle}
                </h2>
                <p className="mt-1.5 text-sm sm:text-base text-civic-secondary leading-relaxed">
                  {t.assistant.welcomeMessage}
                </p>
              </div>
            </div>

            <div className="border-t border-civic-border pt-5">
              <p className="text-xs font-bold uppercase tracking-wider text-civic-secondary">
                {t.assistant.examplesHeading}
              </p>
              <div className="mt-3 flex flex-wrap gap-2.5">
                {exampleQuestions.map((q) => (
                  <button
                    key={q}
                    type="button"
                    lang={language}
                    disabled={isSubmitting}
                    onClick={() => void handleSendQuery(q)}
                    className="min-h-[44px] rounded-md border border-navy-200 bg-navy-50/70 px-4 py-2.5 text-left text-sm font-medium text-navy-900 transition-colors hover:bg-navy-900 hover:text-white hover:border-navy-900 active:bg-navy-950 disabled:opacity-50"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Chat Thread */}
        {messages.map((msg) => {
          if (msg.role === "user") {
            return (
              <div key={msg.id} className="flex justify-end">
                <div className="max-w-[90%] sm:max-w-[78%] rounded-lg rounded-tr-none bg-navy-900 px-4 py-3 text-white shadow-card">
                  <div className="flex items-center justify-between gap-4 text-[11px] text-slate-300 mb-1">
                    <span className="font-semibold">{t.assistant.youLabel}</span>
                    <span>{msg.timestamp}</span>
                  </div>
                  <p
                    lang={msg.language}
                    className="text-sm sm:text-base leading-relaxed whitespace-pre-wrap"
                  >
                    {msg.text}
                  </p>
                </div>
              </div>
            );
          }

          if (msg.error) {
            return (
              <div key={msg.id} className="flex justify-start">
                <div className="w-full max-w-3xl rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-950 shadow-card">
                  <div className="flex items-start gap-2.5">
                    <AlertCircle
                      className="h-5 w-5 text-red-700 shrink-0 mt-0.5"
                      aria-hidden="true"
                    />
                    <div className="flex-1">
                      <p className="font-semibold">{msg.error.message}</p>
                      <p className="mt-1 text-xs text-red-800">
                        Code: {msg.error.code}
                      </p>
                      {msg.error.canRetry && msg.queryText && (
                        <button
                          type="button"
                          onClick={() => void handleSendQuery(msg.queryText)}
                          className="mt-3 inline-flex items-center gap-1.5 rounded-md border border-red-300 bg-white px-3 py-1.5 text-xs font-semibold text-red-900 hover:bg-red-100"
                        >
                          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>{t.assistant.retryButton}</span>
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            );
          }

          return (
            <div key={msg.id} className="flex justify-start">
              <div className="w-full max-w-4xl space-y-1.5">
                <div className="flex items-center gap-2 px-1 text-xs text-civic-secondary">
                  <span className="font-semibold text-navy-900">
                    {t.assistant.assistantLabel}
                  </span>
                  <span>•</span>
                  <span>{msg.timestamp}</span>
                </div>
                <SchemeAnswerCard
                  message={msg}
                  uiLanguage={language}
                  feedbackEnabled={feedbackEnabled}
                  onSubmitFeedback={handleSubmitFeedback}
                  onLoadDemoPreview={handleLoadDemoPreview}
                />
              </div>
            </div>
          );
        })}

        {/* Loading Indicator */}
        {isSubmitting && (
          <div className="flex justify-start">
            <div className="civic-card w-full max-w-md p-4 flex items-center gap-3 bg-white">
              <Loader2
                className="h-5 w-5 text-navy-700 animate-spin shrink-0"
                aria-hidden="true"
              />
              <div>
                <p className="text-sm font-medium text-navy-900">
                  {t.assistant.loadingText}
                </p>
                <div className="mt-2 h-2 w-48 rounded bg-civic-muted overflow-hidden">
                  <div className="h-full w-1/2 bg-navy-700/40 animate-pulse rounded" />
                </div>
              </div>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Quick Example Chips when Conversation Active */}
      {messages.length > 0 && (
        <div className="mb-3 flex items-center gap-2 overflow-x-auto pb-1">
          {exampleQuestions.map((q) => (
            <button
              key={q}
              type="button"
              lang={language}
              disabled={isSubmitting}
              onClick={() => void handleSendQuery(q)}
              className="shrink-0 rounded-full border border-civic-border bg-white px-3.5 py-1.5 text-xs font-medium text-navy-900 hover:bg-navy-50 hover:border-navy-700/40 disabled:opacity-50"
            >
              {q}
            </button>
          ))}
        </div>
      )}

      {/* Sticky Accessible Input Composer */}
      <div className="sticky bottom-2 z-20 civic-card border-navy-900/15 bg-white p-3 sm:p-4 shadow-elevated">
        {/* Voice / Input Status Alerts */}
        {isListening && (
          <div
            role="status"
            aria-live="polite"
            className="mb-2.5 flex items-center justify-between gap-2 rounded-md border border-amber-200 bg-saffron-50 px-3 py-2 text-xs sm:text-sm text-amber-950"
          >
            <div className="flex items-center gap-2 font-medium">
              <span className="h-2.5 w-2.5 rounded-full bg-saffron-600 animate-ping" />
              <span>{t.assistant.micListening}</span>
            </div>
            {interimSpeech && (
              <span className="truncate italic text-saffron-700 max-w-[50%]">
                “{interimSpeech}”
              </span>
            )}
          </div>
        )}

        {voiceError && (
          <div
            role="alert"
            className="mb-2.5 flex items-start gap-2 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-900"
          >
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
            <span>{voiceError}</span>
          </div>
        )}

        {inputError && (
          <div
            role="alert"
            className="mb-2.5 flex items-start gap-2 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-900"
          >
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
            <span>{inputError}</span>
          </div>
        )}

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleSendQuery();
          }}
          className="flex flex-col gap-2.5"
        >
          <div className="flex items-end gap-2 sm:gap-3">
            {/* Prominent Microphone Button */}
            <button
              type="button"
              onClick={handleToggleVoice}
              disabled={isSubmitting}
              aria-label={
                isListening ? t.assistant.micStop : t.assistant.micStart
              }
              aria-pressed={isListening}
              title={
                speechSupported
                  ? isListening
                    ? t.assistant.micStop
                    : t.assistant.micStart
                  : t.assistant.micUnsupported
              }
              className={`flex h-12 w-12 sm:h-13 sm:w-13 shrink-0 items-center justify-center rounded-md border transition-all ${
                isListening
                  ? "mic-listening-ring border-saffron-600 bg-saffron-500 text-white"
                  : speechSupported
                    ? "border-navy-200 bg-navy-50 text-navy-900 hover:bg-navy-900 hover:text-white"
                    : "border-civic-border bg-civic-muted text-slate-400"
              }`}
            >
              {isListening ? (
                <MicOff
                  className="h-5 w-5"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
              ) : (
                <Mic
                  className="h-5 w-5"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
              )}
            </button>

            {/* Large Question Input */}
            <div className="relative flex-1">
              <label htmlFor="scheme-query-input" className="sr-only">
                {t.assistant.inputPlaceholder}
              </label>
              <textarea
                id="scheme-query-input"
                ref={inputRef}
                rows={2}
                lang={language}
                value={inputText}
                onChange={(e) => {
                  setInputText(e.target.value);
                  if (inputError) setInputError(null);
                }}
                onKeyDown={handleKeyDown}
                maxLength={maxQueryLength + 50}
                placeholder={t.assistant.inputPlaceholder}
                className="w-full resize-none rounded-md border border-civic-border bg-civic-bg px-3.5 py-2.5 text-sm sm:text-base text-civic-text placeholder:text-slate-500 focus:border-navy-700 focus:bg-white focus:outline-none"
              />
            </div>

            {/* Send Button */}
            <button
              type="submit"
              disabled={isSubmitting || !inputText.trim()}
              className="civic-btn-saffron h-12 px-4 sm:px-5 shrink-0 text-sm sm:text-base"
            >
              {isSubmitting ? (
                <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
              ) : (
                <>
                  <Send
                    className="h-4 w-4 sm:h-5 sm:w-5"
                    strokeWidth={1.75}
                    aria-hidden="true"
                  />
                  <span className="hidden sm:inline">{t.assistant.sendButton}</span>
                </>
              )}
            </button>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-civic-secondary px-1">
            <span>{t.assistant.micHint}</span>
            <span
              className={
                inputText.length > maxQueryLength
                  ? "font-semibold text-red-700"
                  : ""
              }
            >
              {inputText.length}/{maxQueryLength} {t.assistant.charCountSuffix}
            </span>
          </div>
        </form>
      </div>
    </div>
  );
};
