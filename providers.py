"""Fournisseurs de modèles de langage (LLM) pour la génération des réponses.

Gratuits :
  - openrouter : modèles gratuits en ligne, clé sur https://openrouter.ai/keys
  - ollama : modèle local sur votre PC, sans clé ni Internet (https://ollama.com)
  - groq   : API en ligne gratuite, clé sur https://console.groq.com/keys
  - gemini : API Google gratuite, clé sur https://aistudio.google.com/apikey
Payant (optionnel) :
  - claude : API Anthropic

Choix via LLM_PROVIDER dans .env (openrouter | ollama | groq | gemini | claude).
Sans choix explicite : openrouter → groq → gemini → ollama → claude, selon ce qui est configuré.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Iterator


class ProviderError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = 120):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        raise ProviderError(f"HTTP {e.code} : {body}", e.code) from e
    except urllib.error.URLError as e:
        raise ProviderError(f"connexion impossible : {e.reason}", 0) from e


class OpenAICompatible:
    """Groq et Gemini exposent une API compatible « chat completions »."""

    def __init__(self, name: str, base_url: str, api_key: str, model: str):
        self.name, self.base_url, self.api_key, self.model = name, base_url, api_key, model

    @property
    def label(self) -> str:
        return f"{self.name} ({self.model})"

    def stream(self, system: str, messages: list[dict]) -> Iterator[str]:
        yield from self._stream(self.model, system, messages)

    def _stream(self, model: str, system: str, messages: list[dict], extra_headers: dict | None = None) -> Iterator[str]:
        resp = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": model,
                "messages": [{"role": "system", "content": system}, *messages],
                "stream": True,
                "temperature": 0.2,
                "max_tokens": 2048,
            },
            {"Authorization": f"Bearer {self.api_key}", **(extra_headers or {})},
        )
        with resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                err = chunk.get("error")
                if err:  # erreur envoyée au milieu du flux (OpenRouter)
                    code = err.get("code") if isinstance(err, dict) else None
                    msg = err.get("message", "") if isinstance(err, dict) else str(err)
                    raise ProviderError(str(msg)[:300], code if isinstance(code, int) else 500)
                choices = chunk.get("choices") or []
                if choices:
                    text = (choices[0].get("delta") or {}).get("content")
                    if text:
                        yield text


class OpenRouter(OpenAICompatible):
    """Modèles gratuits d'OpenRouter (https://openrouter.ai) : un compte gratuit, rien à installer.

    OPENROUTER_MODEL vide = choix automatique parmi les modèles GRATUITS (liste mise en cache 1 h),
    Kimi / DeepSeek / Qwen d'abord. Jusqu'à 3 modèles essayés : un modèle saturé ou retiré
    passe la main au suivant. Ce qui est envoyé : la question, l'historique et les fiches trouvées.
    Les modèles gratuits peuvent être servis par des hébergeurs qui conservent les prompts
    (réglages de confidentialité OpenRouter).
    """

    BASE = "https://openrouter.ai/api/v1"
    PREFERRED = ["kimi", "moonshot", "deepseek", "qwen", "nemotron-3-ultra", "gemma-4-31b", "ernie",
                 "nemotron-3.5-super", "llama", "mistral", "openrouter/free"]
    TOO_SMALL = ("nano", "lfm-", "code", "vl-", "vision")
    MIN_SIZE_B = 7  # milliards de paramètres : les plus petits modèles suivent mal les consignes

    @classmethod
    def too_small(cls, model_id: str) -> bool:
        low = model_id.lower()
        if any(t in low for t in cls.TOO_SMALL):
            return True
        # taille lue dans le nom, ex. « llama-3.2-3b » → 3 ; « qwen3-235b-a22b » → 235 (la plus grande)
        sizes = [float(s) for s in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)b(?![a-z])", low)]
        return bool(sizes) and max(sizes) < cls.MIN_SIZE_B
    MAX_TRIES = 3
    _cache = {"at": 0.0, "ids": []}

    def __init__(self, api_key: str, forced_model: str = ""):
        super().__init__("OpenRouter", self.BASE, api_key, forced_model or "auto (gratuit)")
        self.forced = forced_model
        self.last_model: str | None = None

    @property
    def label(self) -> str:
        return f"OpenRouter ({self.last_model or self.model})"

    def free_models(self) -> list[str]:
        if self.forced:
            return [self.forced]
        c = OpenRouter._cache
        if c["ids"] and time.time() - c["at"] < 3600:
            return c["ids"]
        try:
            with urllib.request.urlopen(f"{self.BASE}/models", timeout=20) as r:
                data = json.load(r).get("data", [])
        except Exception:
            return c["ids"] or ["openrouter/free"]

        def free(m):
            p = m.get("pricing") or {}
            return all(str(p.get(k, "1")) in ("0", "0.0") for k in ("prompt", "completion"))

        ids = [m["id"] for m in data
               if free(m) and set((m.get("architecture") or {}).get("output_modalities") or ["text"]) == {"text"}
               and not self.too_small(m["id"])]

        def rank(i):
            low = i.lower()
            return next((n for n, k in enumerate(self.PREFERRED) if k in low), len(self.PREFERRED))

        ids.sort(key=rank)
        c.update(at=time.time(), ids=ids or ["openrouter/free"])
        return c["ids"]

    @staticmethod
    def error_text(e: ProviderError) -> str:
        s = e.status
        if s == 401:
            return "clé OPENROUTER_API_KEY refusée — vérifiez .env puis relancez l'application"
        if s == 402:
            return "OpenRouter demande du crédit pour ce modèle — laissez OPENROUTER_MODEL vide (modèles gratuits)"
        if s == 429:
            return "limite gratuite OpenRouter atteinte (questions par minute ou par jour) — réessayez plus tard"
        if s == 0:
            return "pas de connexion à OpenRouter (Internet ou proxy)"
        return f"OpenRouter a répondu une erreur ({s})"

    def stream(self, system: str, messages: list[dict]) -> Iterator[str]:
        last = None
        for model in self.free_models()[: self.MAX_TRIES]:
            started = False
            try:
                for text in self._stream(model, system, messages, {"X-Title": "Chatbot Quiz RAG"}):
                    started = True
                    self.last_model = model
                    yield text
                if started:
                    return
                last = ProviderError("réponse vide", 503)
            except ProviderError as e:
                last = e
                if started or e.status in (401, 0):  # déjà commencé, ou inutile d'essayer un autre modèle
                    raise ProviderError(self.error_text(e), e.status) from e
        last = last or ProviderError("aucun modèle gratuit disponible", 503)
        raise ProviderError(self.error_text(last), last.status) from last


class Ollama:
    def __init__(self, model: str, host: str):
        self.name, self.model, self.host = "ollama", model, host.rstrip("/")

    @property
    def label(self) -> str:
        return f"Ollama local ({self.model})"

    @staticmethod
    def is_running(host: str) -> bool:
        try:
            with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=2):
                return True
        except Exception:
            return False

    def stream(self, system: str, messages: list[dict]) -> Iterator[str]:
        resp = _post_json(
            f"{self.host}/api/chat",
            {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, *messages],
                "stream": True,
                "options": {"temperature": 0.2},
            },
            timeout=600,
        )
        with resp:
            for raw in resp:
                if not raw.strip():
                    continue
                chunk = json.loads(raw)
                if chunk.get("error"):
                    raise ProviderError(chunk["error"])
                text = (chunk.get("message") or {}).get("content")
                if text:
                    yield text
                if chunk.get("done"):
                    break


class Claude:
    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic
        self.name, self.model = "claude", model
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()

    @property
    def label(self) -> str:
        return f"Claude ({self.model})"

    def stream(self, system: str, messages: list[dict]) -> Iterator[str]:
        try:
            with self._client.beta.messages.stream(
                model=self.model,
                max_tokens=2000,
                system=system,
                messages=messages,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                yield from stream.text_stream
                if stream.get_final_message().stop_reason == "refusal":
                    raise ProviderError("réponse refusée par le modèle")
        except self._anthropic.APIStatusError as e:
            msg = ""
            if isinstance(e.body, dict):
                msg = (e.body.get("error") or {}).get("message", "")
            if "credit balance" in msg:
                raise ProviderError("crédit API épuisé — rechargez sur console.anthropic.com (Plans & Billing)") from e
            if isinstance(e, self._anthropic.AuthenticationError):
                raise ProviderError("clé API invalide — vérifiez ANTHROPIC_API_KEY dans .env") from e
            raise ProviderError(f"erreur {e.status_code} : {msg or e.__class__.__name__}") from e
        except self._anthropic.APIError as e:
            raise ProviderError(f"{e.__class__.__name__} : {e}") from e


def get_provider(claude_model: str = "claude-opus-5-5"):
    """Retourne (fournisseur ou None, message explicatif)."""
    env = os.environ.get
    choice = (env("LLM_PROVIDER") or "").strip().lower()
    groq_key, gemini_key = env("GROQ_API_KEY", "").strip(), env("GEMINI_API_KEY", "").strip()
    ollama_host = env("OLLAMA_HOST", "http://localhost:11434")
    if not ollama_host.startswith("http"):
        ollama_host = "http://" + ollama_host

    def make(name):
        if name == "openrouter":
            key = env("OPENROUTER_API_KEY", "").strip()
            if not key:
                return None, "OPENROUTER_API_KEY manquante"
            return OpenRouter(key, env("OPENROUTER_MODEL", "").strip()), ""
        if name == "groq":
            if not groq_key:
                return None, "GROQ_API_KEY manquante"
            return OpenAICompatible("Groq", "https://api.groq.com/openai/v1", groq_key,
                                    env("GROQ_MODEL", "llama-3.3-70b-versatile")), ""
        if name == "gemini":
            if not gemini_key:
                return None, "GEMINI_API_KEY manquante"
            return OpenAICompatible("Gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
                                    gemini_key, env("GEMINI_MODEL", "gemini-2.5-flash")), ""
        if name == "ollama":
            if not Ollama.is_running(ollama_host):
                return None, f"Ollama ne répond pas sur {ollama_host}"
            return Ollama(env("OLLAMA_MODEL", "qwen2.5:7b"), ollama_host), ""
        if name == "claude":
            if not (env("ANTHROPIC_API_KEY") or env("ANTHROPIC_AUTH_TOKEN")):
                return None, "ANTHROPIC_API_KEY manquante"
            try:
                return Claude(claude_model), ""
            except Exception as e:
                return None, str(e)
        return None, f"fournisseur inconnu : {name}"

    if choice:
        return make(choice)
    reasons = []
    for name in ("openrouter", "groq", "gemini", "ollama", "claude"):
        p, why = make(name)
        if p:
            return p, ""
        reasons.append(why)
    return None, "aucun modèle configuré (" + " ; ".join(reasons) + ")"
