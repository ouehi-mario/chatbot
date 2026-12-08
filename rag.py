"""Moteur RAG : recherche BM25 sur le corpus + génération de réponse avec Claude.

Sans clé API (ou si l'appel échoue), le chatbot répond en mode extractif :
il renvoie directement la réponse de la fiche la plus pertinente.

Usage en ligne de commande :
    python rag.py "Où est né le judo ?"
    python rag.py            # mode interactif
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from providers import get_provider

MODEL = "claude-opus-5-5"
MAX_HISTORY = 12                # previous turns sent back (text only)
MAX_QUESTION = 2000             # characters
JOB_TTL_S = 3600                # non utilisé : le chatbot n'a pas de tâches en arrière-plan

CORPUS = Path(__file__).parent / "data" / "corpus.jsonl"
ENV_FILE = Path(__file__).parent / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    """Charge les lignes CLE=valeur du fichier .env (sans écraser l'environnement existant)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


load_env()

STOPWORDS = set("""
a au aux avec ce ces dans de des du elle en et eux il je la le les leur lui ma mais me meme mes moi mon ne nos
notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous c d j l m n s t
y est sont ete etre avoir ont a-t-il t-il t-on t'on on quel quelle quels quelles comment combien appelle appelles
donne dont cette cet lors faut il-y quoi
""".split())


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def stem(tok: str) -> str:
    # Racinisation très légère pour le français (pluriels / féminins simples).
    for suf in ("ements", "ement", "ations", "ation", "euses", "euse", "eurs", "eur", "es", "s", "e"):
        if len(tok) > len(suf) + 2 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", normalize(text).replace("'", " ").replace("’", " "))
    return [stem(t) for t in toks if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


@dataclass
class Hit:
    doc: dict
    score: float


class Retriever:
    """BM25 (k1=1.5, b=0.75). La question est pondérée plus fort que la réponse."""

    def __init__(self, path: Path = CORPUS, k1: float = 1.5, b: float = 0.75):
        if not path.exists():
            raise FileNotFoundError(f"{path} introuvable : lancez d'abord `python build_index.py`.")
        with path.open(encoding="utf-8") as f:
            self.docs = [json.loads(line) for line in f if line.strip()]
        self.k1, self.b = k1, b
        self.tfs, self.lens = [], []
        df = Counter()
        for d in self.docs:
            toks = tokenize(d["question"]) * 2 + tokenize(d["answer"]) + tokenize(" ".join(d.get("headings") or []))
            tf = Counter(toks)
            self.tfs.append(tf)
            self.lens.append(len(toks))
            df.update(tf.keys())
        n = len(self.docs)
        self.avgdl = (sum(self.lens) / n) if n else 1.0
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 8) -> list[Hit]:
        q = tokenize(query)
        if not q:
            return []
        scores = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [Hit(self.docs[i], s) for s, i in scores[:k]]


def format_context(hits: list[Hit]) -> str:
    lines = []
    for h in hits:
        d = h.doc
        ref = f"[Q{d['num']}]" if d.get("num") else f"[{d['id']}]"
        if d["question"]:
            lines.append(f"{ref} Question : {d['question']}\n     Réponse : {d['answer'] or '(non renseignée)'}")
        else:
            lines.append(f"{ref} {d['answer']}")
    return "\n".join(lines)


SYSTEM_PROMPT = """Tu es un assistant de quiz de culture générale. Tu réponds en français, brièvement et précisément.
Tu t'appuies UNIQUEMENT sur les fiches fournies dans <fiches>, extraites d'un document de questions/réponses.
- Si une fiche répond à la question, donne la réponse et cite sa référence entre crochets, par ex. [Q1341].
- Si plusieurs fiches sont utiles, combine-les et cite chacune.
- Si aucune fiche ne répond, dis-le simplement (« Je ne trouve pas cette information dans le document. ») sans inventer.
- Ne corrige pas silencieusement le document : si une réponse du document te semble douteuse, donne-la quand même en le signalant."""


class Chatbot:
    def __init__(self, k: int = 12):
        self.retriever = Retriever()
        self.k = k
        self.provider, self.llm_error = get_provider(claude_model=MODEL)

    @property
    def llm_available(self) -> bool:
        return self.provider is not None

    @property
    def mode(self) -> str:
        if self.provider:
            return f"génération : {self.provider.label}"
        return f"mode extractif — {self.llm_error}"

    def extractive_answer(self, hits: list[Hit]) -> str:
        if not hits:
            return "Je ne trouve pas cette information dans le document."
        d = hits[0].doc
        ref = f"[Q{d['num']}]" if d.get("num") else ""
        return f"{d['answer']} {ref}".strip()

    def answer_stream(self, question: str, history: list[dict] | None = None):
        """Génère la réponse morceau par morceau. Retourne (générateur, hits)."""
        if len(question) > MAX_QUESTION:
            return iter([f"Question trop longue ({len(question)} caractères, maximum {MAX_QUESTION}). Raccourcissez-la."]), []
        hits = self.retriever.search(question, self.k)
        if not self.llm_available:
            return iter([self.extractive_answer(hits)]), hits

        def gen():
            # Historique : texte seulement, les MAX_HISTORY derniers messages,
            # en commençant par un message utilisateur.
            msgs = [
                {"role": m["role"], "content": str(m["content"])}
                for m in (history or [])
                if m.get("role") in ("user", "assistant") and m.get("content")
            ][-MAX_HISTORY:]
            while msgs and msgs[0]["role"] != "user":
                msgs.pop(0)
            msgs.append({
                "role": "user",
                "content": f"<fiches>\n{format_context(hits) or '(aucune fiche trouvée)'}\n</fiches>\n\nQuestion : {question}",
            })
            try:
                yield from self.provider.stream(SYSTEM_PROMPT, msgs)
            except Exception as e:
                yield f"{self.extractive_answer(hits)}\n\n_({self.provider.name} indisponible : {e}. Réponse tirée directement de la fiche.)_"

        return gen(), hits


def main():
    bot = Chatbot()
    print(f"{len(bot.retriever.docs)} fiches chargées — {bot.mode}")
    one_shot = " ".join(sys.argv[1:]).strip()
    while True:
        q = one_shot or input("\nVous > ").strip()
        if not q:
            break
        stream, hits = bot.answer_stream(q)
        print("Bot > ", end="")
        for chunk in stream:
            print(chunk, end="", flush=True)
        print("\n  sources :", ", ".join(f"Q{h.doc['num']}({h.score:.1f})" for h in hits[:3]))
        if one_shot:
            break


if __name__ == "__main__":
    main()
