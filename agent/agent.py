"""KI-Telefonassistent fuer 3CX -> LiveKit SIP -> Whisper (speaches) -> Ollama -> TTS.

v4: Prompt aus Datei (pro Anruf neu gelesen), Wissen aus Open-WebUI-Wissenssammlungen (RAG),
    mehrere Weiterleitungsziele, austauschbarer TTS-Server, Sprechtempo.
"""
import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncIterable
from pathlib import Path

import httpx
from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    ChatContext,
    ChatMessage,
    JobContext,
    ModelSettings,
    RunContext,
    cli,
    function_tool,
    get_job_context,
)
from livekit.plugins import openai, silero

log = logging.getLogger("telefon-assistent")
log.setLevel(logging.INFO)

# Werte, die setup_sip.py beim Start ermittelt (z. B. TTS-Modell/Stimme). ENV hat Vorrang.
_RUNTIME = {}
_rt = Path(__file__).with_name("runtime.json")
if _rt.exists():
    _RUNTIME = json.loads(_rt.read_text())


def cfg(key: str, default: str | None = None) -> str | None:
    return os.getenv(key) or _RUNTIME.get(key) or default


AGENT_NAME = cfg("AGENT_NAME", "telefon-assistent")
FIRMA = cfg("FIRMA", "unserer Firma")
SPEACHES_URL = cfg("SPEACHES_URL", "http://speaches:8000/v1")

# --- Weiterleitung -------------------------------------------------------------------------
# TRANSFER_TARGET  = Standardziel, z. B. sip:2100@10.140.62.21
# TRANSFER_TARGETS = optionale Abteilungen, z. B. "Technik=sip:2101@10.140.62.21,Vertrieb=sip:2102@10.140.62.21"
TRANSFER_DEFAULT = cfg("TRANSFER_TARGET")
# "dial" = Agent ruft das Ziel ueber die 3CX an und verbindet (3CX lehnt REFER vom Trunk mit 403 ab)
TRANSFER_MODE = (cfg("TRANSFER_MODE") or "dial").lower()
FEHLGESCHLAGEN = (
    "Weiterleitung fehlgeschlagen, niemand erreichbar. Entschuldige dich kurz und biete an, "
    "Name und Anliegen aufzunehmen. Versprich keinen Rueckruf."
)
# Absicherung fuer kleine LLMs: kuendigt der Agent eine Weiterleitung / einen Abschied an,
# ohne das Tool aufzurufen, fuehren wir die Aktion trotzdem aus.
WEITERLEITEN_RE = re.compile(
    r"\b(ich verbinde (sie|dich)|verbinde (sie|dich) jetzt|"
    r"(leite|werde) (sie|dich|ihre anfrage|deine anfrage)\b.*\b(weiter|weiterleiten|verbinden))",
    re.IGNORECASE,
)
ABSCHIED_RE = re.compile(
    r"\b(auf wiederh[öo]ren|auf wiedersehen|einen sch[öo]nen tag noch|tsch[üu]ss)\b", re.IGNORECASE
)
TRANSFER_TARGETS = {
    k.strip().lower(): v.strip()
    for k, v in (p.split("=", 1) for p in (cfg("TRANSFER_TARGETS") or "").split(",") if "=" in p)
}

# --- Wissen aus Open WebUI -----------------------------------------------------------------
OWUI_URL = (cfg("OWUI_URL") or "").rstrip("/")  # z. B. http://open-webui:8080
OWUI_API_KEY = cfg("OWUI_API_KEY")
KNOWLEDGE_IDS = [k.strip() for k in (cfg("OWUI_KNOWLEDGE_IDS") or "").split(",") if k.strip()]
RAG_K = int(cfg("RAG_K", "2"))

# --- Aussprache ----------------------------------------------------------------------------
# AUSSPRACHE="Citynet=Sitti-nett,3CX=Drei C X"  -> wird nur fuer die Sprachausgabe ersetzt
AUSSPRACHE = [
    (re.compile(rf"\b{re.escape(k.strip())}\b", re.IGNORECASE), v.strip())
    for k, v in (p.split("=", 1) for p in (cfg("AUSSPRACHE") or "").split(",") if "=" in p)
]


def aussprechen(text: str) -> str:
    for muster, ersatz in AUSSPRACHE:
        text = muster.sub(ersatz, text)
    return text


async def _aussprache_stream(text: AsyncIterable[str]) -> AsyncIterable[str]:
    # Token kommen gestueckelt ("City" + "net"): bis zum letzten Leerzeichen puffern
    puffer = ""
    async for teil in text:
        puffer += teil
        cut = max(puffer.rfind(" "), puffer.rfind("\n"))
        if cut >= 0:
            yield aussprechen(puffer[: cut + 1])
            puffer = puffer[cut + 1 :]
    if puffer:
        yield aussprechen(puffer)


# --- Prompt --------------------------------------------------------------------------------
PROMPT_FILE = cfg("PROMPT_FILE", "/config/prompt.md")
GREETING = cfg(
    "GREETING", f"Guten Tag, Sie sprechen mit dem KI-Assistenten von {FIRMA}. Wie kann ich Ihnen helfen?"
)

BASIS_REGELN = f"""Du bist die freundliche Telefonassistenz von {FIRMA}.
Regeln:
- Sprich immer Deutsch und siez den Anrufer.
- Antworte kurz: ein bis zwei Saetze. Keine Aufzaehlungen, kein Markdown, keine Emojis.
- Schreibe Zahlen, Uhrzeiten und Abkuerzungen so, wie man sie ausspricht.
- Erfinde nichts. Wenn du etwas nicht weisst oder der Anrufer einen Menschen sprechen moechte,
  biete die Weiterleitung an und rufe nach Zustimmung das Tool `weiterleiten` auf.
- Wenn das Anliegen erledigt ist, verabschiede dich und rufe das Tool `auflegen` auf.
"""


def build_instructions() -> str:
    """Wird bei jedem Anruf neu gebaut: Aenderungen an prompt.md gelten ab dem naechsten Anruf."""
    teile = [BASIS_REGELN]
    p = Path(PROMPT_FILE)
    if p.exists():
        teile.append("Wissen und Vorgaben des Unternehmens:\n" + p.read_text(encoding="utf-8"))
    elif cfg("SYSTEM_PROMPT"):
        teile.append(cfg("SYSTEM_PROMPT"))
    if TRANSFER_TARGETS:
        teile.append(
            "Moegliche Weiterleitungsziele fuer das Tool `weiterleiten`: "
            + ", ".join(k.capitalize() for k in TRANSFER_TARGETS)
            + ". Ohne passendes Ziel leer lassen (Zentrale)."
        )
    return "\n\n".join(teile)


async def wissen_suchen(frage: str) -> str:
    """Sucht passende Textstellen in den Open-WebUI-Wissenssammlungen."""
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.post(
                f"{OWUI_URL}/api/v1/retrieval/query/collection",
                headers={"Authorization": f"Bearer {OWUI_API_KEY}"},
                json={"collection_names": KNOWLEDGE_IDS, "query": frage, "k": RAG_K},
            )
            r.raise_for_status()
            data = r.json()
        docs = [d for g in (data.get("documents") or []) for d in (g or [])]
        dist = [x for g in (data.get("distances") or []) for x in (g or [])]
        quellen = [m.get("name", "?") for g in (data.get("metadatas") or []) for m in (g or [])]
        log.info("Wissenssuche %r -> %s", frage, list(zip(quellen, [round(x, 3) for x in dist])))
        chunks = [d for d in docs if d][:RAG_K]
        return "\n---\n".join(c.strip()[:600] for c in chunks)
    except Exception as e:  # noqa: BLE001
        log.warning("Wissenssuche fehlgeschlagen: %s", e)
        return ""


class Telefonassistent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=build_instructions())
        self.verbindung_laeuft = False

    async def tts_node(self, text: AsyncIterable[str], model_settings: ModelSettings):
        if not AUSSPRACHE:
            return Agent.default.tts_node(self, text, model_settings)
        return Agent.default.tts_node(self, _aussprache_stream(text), model_settings)

    async def on_user_turn_completed(self, turn_ctx: ChatContext, new_message: ChatMessage) -> None:
        # Vor jeder Antwort passende Stellen aus der Wissenssammlung holen (RAG)
        text = new_message.text_content
        if not (OWUI_URL and OWUI_API_KEY and KNOWLEDGE_IDS and text):
            return
        wissen = await wissen_suchen(text)
        if wissen:
            log.info("Wissen gefunden (%d Zeichen)", len(wissen))
            turn_ctx.add_message(
                role="system",
                content=(
                    "Auszug aus der Wissensdatenbank. Nutze ihn NUR, wenn er die aktuelle Frage "
                    "des Anrufers direkt beantwortet. Sonst ignoriere ihn vollstaendig und lies "
                    "ihn niemals vor:\n" + wissen
                ),
            )

    @function_tool()
    async def weiterleiten(self, context: RunContext, ziel: str = "") -> str:
        """Verbindet den Anrufer mit einem Mitarbeiter. Immer aufrufen, wenn du den Anrufer verbinden oder weiterleiten willst.

        Args:
            ziel: Abteilung aus der Liste der Weiterleitungsziele. Leer lassen fuer die Zentrale.
        """
        return await self.verbinden(context.session, ziel)

    async def verbinden(self, session: AgentSession, ziel: str = "") -> str:
        if self.verbindung_laeuft:
            return "Weiterleitung laeuft bereits."
        self.verbindung_laeuft = True
        ergebnis = await self._verbinden(session, ziel)
        if ergebnis != "Weitergeleitet.":
            self.verbindung_laeuft = False
        return ergebnis

    async def _verbinden(self, session: AgentSession, ziel: str) -> str:
        target = TRANSFER_TARGETS.get(ziel.strip().lower()) or TRANSFER_DEFAULT
        if not target:
            return "Weiterleitung ist nicht eingerichtet. Biete an, eine Nachricht aufzunehmen."
        job = get_job_context()
        caller = next(
            (p for p in job.room.remote_participants.values()
             if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP),
            None,
        )
        if caller is None:
            return "Kein Anrufer gefunden."
        log.info("Weiterleitung an %s (ziel=%r, modus=%s)", target, ziel, TRANSFER_MODE)
        await session.say("Einen Moment bitte, ich verbinde Sie.")

        if TRANSFER_MODE == "refer":
            try:
                await job.api.sip.transfer_sip_participant(
                    api.TransferSIPParticipantRequest(
                        room_name=job.room.name,
                        participant_identity=caller.identity,
                        transfer_to=target,
                    )
                )
            except Exception as e:  # noqa: BLE001
                log.error("Weiterleitung fehlgeschlagen: %s", e)
                return FEHLGESCHLAGEN
            return "Weitergeleitet."

        # Modus "dial": Kollegin ueber die 3CX anrufen und in dieses Gespraech holen
        nummer = re.sub(r"^sips?:", "", target).split("@")[0]
        trunk_id = cfg("OUTBOUND_TRUNK_ID")
        if not trunk_id:
            log.error("Weiterleitung: kein OUTBOUND_TRUNK_ID (setup_sip.py pruefen)")
            return FEHLGESCHLAGEN
        anruf = dict(
            sip_trunk_id=trunk_id,
            sip_call_to=nummer,
            room_name=job.room.name,
            participant_identity=f"mitarbeiter_{nummer}",
            participant_name="Mitarbeiter",
            wait_until_answered=True,
        )
        if caller.attributes.get("sip.phoneNumber"):  # Kollegin sieht die Nummer des Anrufers
            anruf["sip_number"] = caller.attributes["sip.phoneNumber"]
        try:
            await job.api.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(**anruf)
            )
        except Exception as e:  # noqa: BLE001
            log.error("Weiterleitung an %s fehlgeschlagen: %s", nummer, e)
            return FEHLGESCHLAGEN
        log.info("Mitarbeiter %s hat abgehoben, Agent steigt aus", nummer)
        job.shutdown(reason="weitergeleitet")
        return "Weitergeleitet."

    @function_tool()
    async def auflegen(self, context: RunContext) -> str:
        """Beendet das Telefonat. Nur aufrufen, nachdem du dich verabschiedet hast."""
        await context.wait_for_playout()
        job = get_job_context()
        await job.api.room.delete_room(api.DeleteRoomRequest(room=job.room.name))
        return "Aufgelegt."


def build_stt():
    kwargs = dict(
        model=cfg("STT_MODEL", "Systran/faster-whisper-small"),
        language="de",
        base_url=SPEACHES_URL,
        api_key="speaches",
    )
    # Fachbegriffe als Hinweis fuer Whisper, z. B. "Citynet, Kundennummer, Stoerung, Router"
    if cfg("STT_PROMPT"):
        kwargs["prompt"] = cfg("STT_PROMPT")
    return openai.STT(**kwargs)


def build_tts():
    if (cfg("TTS_PROVIDER") or "").lower() == "murf":
        from livekit.plugins import murf  # braucht MURF_API_KEY als Umgebungsvariable

        return murf.TTS(
            voice=cfg("MURF_VOICE", "de-DE-matthias"),
            style=cfg("MURF_STYLE", "Conversational"),
            model=cfg("MURF_MODEL", "FALCON"),
        )
    kwargs = dict(
        model=cfg("TTS_MODEL"),
        voice=cfg("TTS_VOICE", "default"),
        base_url=cfg("TTS_BASE_URL", SPEACHES_URL),
        api_key=cfg("TTS_API_KEY", "speaches"),
    )
    if cfg("TTS_SPEED"):
        kwargs["speed"] = float(cfg("TTS_SPEED"))
    if cfg("TTS_FORMAT"):  # z. B. "wav" fuer VoxCPM2/vLLM-Omni
        kwargs["response_format"] = cfg("TTS_FORMAT")
    return openai.TTS(**kwargs)


server = AgentServer()


@server.rtc_session(agent_name=AGENT_NAME)
async def telefon(ctx: JobContext) -> None:
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=build_stt(),
        llm=openai.LLM(
            model=cfg("LLM_MODEL", "qwen2.5:7b"),
            base_url=cfg("LLM_BASE_URL", "http://ollama:11434/v1"),
            api_key=cfg("LLM_API_KEY", "ollama"),
            temperature=0.3,
        ),
        tts=build_tts(),
    )
    agent = Telefonassistent()

    async def _auto_weiterleiten(ziel: str) -> None:
        log.info("Absicherung: Weiterleitung angekuendigt, aber kein Tool-Aufruf -> verbinde (ziel=%r)", ziel)
        if await agent.verbinden(session, ziel) != "Weitergeleitet.":
            await session.say("Leider ist gerade niemand erreichbar. Kann ich Ihnen anders weiterhelfen?")

    async def _auto_auflegen() -> None:
        log.info("Absicherung: Verabschiedung erkannt -> lege auf")
        await asyncio.sleep(1.5)
        await ctx.api.room.delete_room(api.DeleteRoomRequest(room=ctx.room.name))

    @session.on("conversation_item_added")
    def _protokoll(ev) -> None:
        # Gespraechsprotokoll im Log: was Whisper verstanden und was das LLM geantwortet hat
        rolle = getattr(ev.item, "role", None)
        if not rolle:  # z. B. AgentHandoff-Eintraege haben keine Rolle
            return
        text = ev.item.text_content or ""
        log.info("GESPRAECH %s: %s", rolle, text)
        if rolle != "assistant" or agent.verbindung_laeuft:
            return
        if WEITERLEITEN_RE.search(text) and not text.strip().endswith("?"):
            t = text.lower()
            ziel = next((k for k in TRANSFER_TARGETS if k in t), "")
            asyncio.create_task(_auto_weiterleiten(ziel))
        elif ABSCHIED_RE.search(text):
            asyncio.create_task(_auto_auflegen())

    await session.start(room=ctx.room, agent=agent)
    await session.say(GREETING)


if __name__ == "__main__":
    cli.run_app(server)
