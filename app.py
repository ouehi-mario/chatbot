"""Interface Streamlit du chatbot RAG.  Lancer : streamlit run app.py"""
from __future__ import annotations

import random
import re
import uuid
from typing import Any

import streamlit as st

from rag import MAX_QUESTION, Chatbot

st.set_page_config(
    page_title="Quiz culture générale",
    page_icon=":material/school:",
    layout="centered",
)

CURSOR = ":primary[▍]"
AVATARS = {"user": ":material/person:", "assistant": ":material/school:"}
SUGGESTIONS = {
    ":material/sports_martial_arts: Sports": "Où est né le judo ?",
    ":material/menu_book: Français": "Quel est le vrai nom de Molière ?",
    ":material/public: Géographie": "Quel climat chaud et humide rencontre-t-on autour de l'équateur ?",
    ":material/eco: SVT": "Quel insecte est responsable du paludisme ?",
    ":material/science: Physique-chimie": "Quel élément chimique a pour numéro atomique Z=6 ?",
    ":material/psychology: Philosophie": "Qui a dit « philosopher, c'est apprendre à mourir » ?",
}
Message = dict[str, Any]


@st.cache_resource
def get_bot() -> Chatbot:
    return Chatbot()


bot = get_bot()
docs = bot.retriever.docs


# ---------- état de session ----------

def new_id() -> str:
    return uuid.uuid4().hex[:8]


def chats() -> dict[str, list[Message]]:
    return st.session_state.setdefault("chats", {})


def chat_id() -> str:
    return st.session_state.setdefault("chat_id", new_id())


def messages() -> list[Message]:
    return chats().setdefault(chat_id(), [])


def new_chat() -> None:
    if messages():
        st.session_state.chat_id = new_id()


def open_chat(target: str) -> None:
    st.session_state.chat_id = target


def new_challenge() -> None:
    st.session_state.challenge = random.randrange(len(docs))


# ---------- rendu ----------

def with_badges(text: str) -> str:
    """Transforme les références [Q1341] en badges."""
    return re.sub(r"\[Q(\d+)\]", r":orange-badge[Q\1]", text)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    n = len(sources)
    with st.expander(f"{n} fiche{'s' if n > 1 else ''} consultée{'s' if n > 1 else ''}",
                     icon=":material/library_books:", type="compact"):
        for s in sources:
            st.markdown(f":orange-badge[Q{s['num']}] {s['question']} → **{s['answer']}**")
            st.caption(f"{s['source']} · pertinence {s['score']:.2f}")


def render_assistant(msg: Message) -> None:
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        st.markdown(with_badges(msg["content"]))
        render_sources(msg["sources"])
        st.feedback("thumbs", key=f"feedback_{msg['id']}", persist_state="session")


def respond(question: str, history: list[Message]) -> Message:
    llm_history = [{"role": m["role"], "content": m["content"]} for m in history]
    stream, hits = bot.answer_stream(question, llm_history)
    sources = [
        {"num": h.doc.get("num"), "question": h.doc["question"], "answer": h.doc["answer"],
         "source": h.doc["source"], "score": h.score}
        for h in hits[:6]
    ]
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        answer = st.write_stream(stream, cursor=CURSOR)
        render_sources(sources)
    return {"id": new_id(), "role": "assistant", "content": str(answer), "sources": sources}


def transcript(history: list[Message]) -> str:
    return "\n\n".join(
        f"**{'Vous' if m['role'] == 'user' else 'Assistant'} :** {m['content']}" for m in history
    )


# ---------- barre latérale ----------

with st.sidebar:
    st.header("Quiz culture G", icon=":material/school:", anchor=False)
    with st.container(horizontal=True):
        st.metric("Fiches", f"{len(docs):,}".replace(",", " "), border=True)
        st.metric("Pages", len({d["source"] for d in docs}), border=True)
    if bot.llm_available:
        st.badge("Assistant IA actif", icon=":material/auto_awesome:", color="green")
    else:
        st.badge("Mode extractif", icon=":material/bolt:", color="orange")
        st.caption(bot.llm_error)

    st.button("Nouvelle conversation", icon=":material/edit_square:", width="stretch",
              on_click=new_chat)

    recent = [(cid, c) for cid, c in reversed(chats().items()) if c]
    if recent:
        st.caption("Récentes")
        with st.container(gap=None):
            for cid, c in recent:
                label = c[0]["content"][:48]
                st.button(f"**{label}**" if cid == chat_id() else label, type="tertiary",
                          wrap=False, key=f"chat_{cid}", on_click=open_chat, args=(cid,))

    st.space("small")
    with st.container(border=True):
        st.subheader("Défi du moment", icon=":material/emoji_events:", anchor=False)
        if "challenge" not in st.session_state:
            new_challenge()
        d = docs[st.session_state.challenge]
        st.markdown(f":orange-badge[Q{d['num']}] {d['question']}")
        with st.expander("Voir la réponse", icon=":material/visibility:", type="compact"):
            st.markdown(f"**{d['answer']}**")
        st.button("Autre question", icon=":material/shuffle:", type="tertiary",
                  on_click=new_challenge)

    st.space("small")
    st.caption(":material/design_services: Conçu par **OUEHI GUY-MARIO**")
    st.link_button("WhatsApp : 05 54 82 68 02", "https://wa.me/2250554826802",
                   icon=":material/chat:", type="tertiary")


# ---------- conversation ----------

prompt = st.chat_input("Posez une question (ex. : Où est né le judo ?)",
                       max_chars=MAX_QUESTION, submit_mode="disable")
history = messages()

suggestion_key = f"suggestion_{chat_id()}"
if prompt is None and not history and (picked := st.session_state.get(suggestion_key)):
    prompt = SUGGESTIONS[picked]

if not history and prompt is None:
    st.space("large")
    with st.container(horizontal_alignment="center", gap="small"):
        st.title("Révisez votre culture générale", anchor=False, text_alignment="center")
        st.markdown(
            f":gray[Posez n'importe quelle question : je cherche la réponse parmi les "
            f"{len(docs)} fiches du document et je cite mes sources.]",
            text_alignment="center",
        )
        st.space("small")
        st.pills("Exemples de questions", list(SUGGESTIONS), label_visibility="collapsed",
                 key=suggestion_key)
elif history:
    with st.container(horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):
        st.markdown(f"**{history[0]['content'][:70]}**", width="content")
        st.download_button("", transcript(history), file_name="conversation.md",
                           mime="text/markdown", icon=":material/download:", type="tertiary",
                           on_click="ignore", help="Télécharger la conversation")
    for m in history:
        if m["role"] == "user":
            with st.chat_message("user", avatar=AVATARS["user"]):
                st.markdown(m["content"])
        else:
            render_assistant(m)

if prompt:
    chats()[chat_id()] = chats().pop(chat_id())  # conversation active en tête des récentes
    previous = list(history)
    history.append({"id": new_id(), "role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)
    history.append(respond(prompt, previous))
    st.rerun()
