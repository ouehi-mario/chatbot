"""Assemble les pages transcrites (data/pages/*.json) en un corpus unique pour le RAG.

Sorties :
  data/corpus.jsonl  - un document par question/réponse (utilisé par le retriever)
  data/corpus.md     - version lisible, triée par numéro
Affiche aussi un contrôle qualité : doublons et numéros manquants.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
PAGES = ROOT / "data" / "pages"
OUT_JSONL = ROOT / "data" / "corpus.jsonl"
OUT_MD = ROOT / "data" / "corpus.md"


def load_pages():
    for path in sorted(PAGES.glob("*.json")):
        with path.open(encoding="utf-8") as f:
            yield path, json.load(f)


def main():
    docs, extras = [], []
    for path, page in load_pages():
        for it in page.get("items", []):
            q = (it.get("question") or "").strip()
            a = (it.get("answer") or "").strip()
            if not q:
                continue
            docs.append({
                "id": f"q{it.get('num')}",
                "num": it.get("num"),
                "question": q,
                "answer": a,
                "source": page.get("source", path.name),
                "page": page.get("page_number"),
                "headings": page.get("headings", []),
            })
        other = (page.get("other_text") or "").strip()
        if other:
            extras.append({
                "id": f"txt-{path.stem}",
                "num": None,
                "question": "",
                "answer": other,
                "source": page.get("source", path.name),
                "page": page.get("page_number"),
                "headings": page.get("headings", []),
            })

    docs.sort(key=lambda d: (d["num"] is None, d["num"] or 0))

    # Contrôle qualité
    nums = [d["num"] for d in docs if isinstance(d["num"], int)]
    seen, dups = set(), set()
    for n in nums:
        (dups if n in seen else seen).add(n)
    missing = []
    if nums:
        missing = [n for n in range(min(nums), max(nums) + 1) if n not in seen]

    all_docs = docs + extras
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# Corpus extrait des images\n\n")
        for d in docs:
            f.write(f"{d['num']}) {d['question']} → **{d['answer']}**  \n")
        for e in extras:
            f.write(f"\n---\n_{e['source']}_\n\n{e['answer']}\n")

    print(f"{len(docs)} questions/réponses + {len(extras)} blocs de texte libre")
    if nums:
        print(f"Numéros : {min(nums)} → {max(nums)}")
    print(f"Doublons : {sorted(dups) or 'aucun'}")
    print(f"Manquants ({len(missing)}) : {missing[:50]}{' …' if len(missing) > 50 else ''}")
    empty = [d["num"] for d in docs if not d["answer"]]
    print(f"Sans réponse ({len(empty)}) : {empty[:30]}")
    print(f"Écrit : {OUT_JSONL.relative_to(ROOT)}, {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
