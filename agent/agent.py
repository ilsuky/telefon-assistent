"""KI-Telefonassistent fuer 3CX -> LiveKit SIP -> Whisper (speaches) -> Ollama/Open WebUI -> Piper (speaches)."""
import json
import logging
import os
from pathlib import Path

from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    cli,
    function_tool,
    get_job_context,
)
from livekit.plugins import openai, silero

log = logging.getLogger("telefon-assistent")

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
TRANSFER_TARGET = cfg("TRANSFER_TARGET")  # z. B. sip:200@192.168.10.5

PROMPT = f"""Du bist die freundliche Telefonassistenz von {FIRMA}.
Regeln:
- Sprich immer Deutsch und siez den Anrufer.
- Antworte kurz: ein bis zwei Saetze. Keine Aufzaehlungen, kein Markdown, keine Emojis.
- Schreibe Zahlen, Uhrzeiten und Abkuerzungen so, wie man sie ausspricht.
- Erfinde nichts. Wenn du etwas nicht weisst oder der Anrufer einen Menschen sprechen moechte,
  biete die Weiterleitung an und rufe nach Zustimmung das Tool `weiterleiten` auf.
- Wenn das Anliegen erledigt ist, verabschiede dich und rufe das Tool `auflegen` auf.
"""


class Telefonassistent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=cfg("SYSTEM_PROMPT") or PROMPT)

    @function_tool()
    async def weiterleiten(self, context: RunContext) -> str:
        """Leitet den Anrufer an einen Mitarbeiter weiter. Nur aufrufen, nachdem der Anrufer zugestimmt hat."""
        if not TRANSFER_TARGET:
            return "Weiterleitung ist nicht eingerichtet. Biete an, eine Nachricht aufzunehmen."
        job = get_job_context()
        caller = next(
            (p for p in job.room.remote_participants.values()
             if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP),
            None,
        )
        if caller is None:
            return "Kein Anrufer gefunden."
        await context.session.generate_reply(
            instructions="Sage dem Anrufer kurz, dass du ihn jetzt verbindest."
        )
        try:
            await job.api.sip.transfer_sip_participant(
                api.TransferSIPParticipantRequest(
                    room_name=job.room.name,
                    participant_identity=caller.identity,
                    transfer_to=TRANSFER_TARGET,
                )
            )
        except Exception as e:  # noqa: BLE001
            log.error("Weiterleitung fehlgeschlagen: %s", e)
            return "Weiterleitung fehlgeschlagen. Entschuldige dich und biete Rueckruf an."
        return "Weitergeleitet."

    @function_tool()
    async def auflegen(self, context: RunContext) -> str:
        """Beendet das Telefonat. Nur aufrufen, nachdem du dich verabschiedet hast."""
        await context.wait_for_playout()
        job = get_job_context()
        await job.api.room.delete_room(api.DeleteRoomRequest(room=job.room.name))
        return "Aufgelegt."


server = AgentServer()


@server.rtc_session(agent_name=AGENT_NAME)
async def telefon(ctx: JobContext) -> None:
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=openai.STT(
            model=cfg("STT_MODEL", "Systran/faster-whisper-small"),
            language="de",
            base_url=SPEACHES_URL,
            api_key="speaches",
        ),
        llm=openai.LLM(
            model=cfg("LLM_MODEL", "qwen2.5:7b"),
            base_url=cfg("LLM_BASE_URL", "http://ollama:11434/v1"),
            api_key=cfg("LLM_API_KEY", "ollama"),
            temperature=0.3,
        ),
        tts=openai.TTS(
            model=cfg("TTS_MODEL"),
            voice=cfg("TTS_VOICE", "default"),
            base_url=SPEACHES_URL,
            api_key="speaches",
        ),
    )
    await session.start(room=ctx.room, agent=Telefonassistent())
    await session.generate_reply(
        instructions=(
            f"Begruesse den Anrufer: 'Guten Tag, Sie sprechen mit dem KI-Assistenten von {FIRMA}. "
            "Wie kann ich Ihnen helfen?'"
        )
    )


if __name__ == "__main__":
    cli.run_app(server)
