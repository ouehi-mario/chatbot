"""Modèle de langage (LLM) : OpenRouter uniquement.

Clé gratuite sur https://openrouter.ai/keys, à mettre dans OPENROUTER_API_KEY
(.env en local, Secrets sur Streamlit Cloud).

OPENROUTER_MODEL (optionnel) force un modèle précis ; vide = choix automatique
parmi les modèles GRATUITS. Ce qui est envoyé : la question, l'historique et les
fiches trouvées. Les modèles gratuits peuvent être servis par des hébergeurs qui
conservent les prompts (réglages de confidentialité OpenRouter).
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


class OpenRouter:
    """Modèles gratuits d'OpenRouter (https://openrouter.ai).

    Sans OPENROUTER_MODEL : liste des modèles gratuits (mise en cache 1 h), Kimi / DeepSeek / Qwen
    d'abord. Un seul essai par question (MAX_TRIES) ; en cas d'échec, rag.py répond avec la fiche.
    """

    name = "OpenRouter"
    BASE = "https://openrouter.ai/api/v1"
    PREFERRED = ["kimi", "moonshot", "deepseek", "qwen", "nemotron-3-ultra", "gemma-4-31b", "ernie",
                 "nemotron-3.5-super", "llama", "mistral", "openrouter/free"]
    TOO_SMALL = ("nano", "lfm-", "code", "vl-", "vision")
    MIN_SIZE_B = 7  # milliards de paramètres : les plus petits modèles suivent mal les consignes
    MAX_TRIES = 1  # 1 requête par question : préserve le quota gratuit (50/jour sans crédits)
    _cache = {"at": 0.0, "ids": []}

    def __init__(self, api_key: str, forced_model: str = ""):
        self.api_key = api_key
        self.forced = forced_model
        self.last_model: str | None = None

    @property
    def label(self) -> str:
        return f"OpenRouter ({self.last_model or self.forced or 'auto (gratuit)'})"

    @classmethod
    def too_small(cls, model_id: str) -> bool:
        low = model_id.lower()
        if any(t in low for t in cls.TOO_SMALL):
            return True
        # taille lue dans le nom, ex. « llama-3.2-3b » → 3 ; « qwen3-235b-a22b » → 235 (la plus grande)
        sizes = [float(s) for s in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)b(?![a-z])", low)]
        return bool(sizes) and max(sizes) < cls.MIN_SIZE_B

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
            return "clé OPENROUTER_API_KEY refusée — vérifiez la clé puis relancez l'application"
        if s == 402:
            return "OpenRouter demande du crédit pour ce modèle — laissez OPENROUTER_MODEL vide (modèles gratuits)"
        if s == 429:
            return "limite gratuite OpenRouter atteinte (questions par minute ou par jour) — réessayez plus tard"
        if s == 0:
            return "pas de connexion à OpenRouter (Internet ou proxy)"
        return f"OpenRouter a répondu une erreur ({s})"

    def _stream(self, model: str, system: str, messages: list[dict]) -> Iterator[str]:
        resp = _post_json(
            f"{self.BASE}/chat/completions",
            {
                "model": model,
                "messages": [{"role": "system", "content": system}, *messages],
                "stream": True,
                "temperature": 0.2,
                "max_tokens": 2048,
            },
            {"Authorization": f"Bearer {self.api_key}", "X-Title": "Chatbot Quiz RAG"},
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
                if err:  # erreur envoyée au milieu du flux
                    code = err.get("code") if isinstance(err, dict) else None
                    msg = err.get("message", "") if isinstance(err, dict) else str(err)
                    raise ProviderError(str(msg)[:300], code if isinstance(code, int) else 500)
                choices = chunk.get("choices") or []
                if choices:
                    text = (choices[0].get("delta") or {}).get("content")
                    if text:
                        yield text

    def stream(self, system: str, messages: list[dict]) -> Iterator[str]:
        last = None
        for model in self.free_models()[: self.MAX_TRIES]:
            started = False
            try:
                for text in self._stream(model, system, messages):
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


def get_provider():
    """Retourne (OpenRouter ou None, message explicatif)."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        return None, "OPENROUTER_API_KEY manquante"
    return OpenRouter(key, os.environ.get("OPENROUTER_MODEL", "").strip()), ""
