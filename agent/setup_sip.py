"""Einmalige/idempotente Einrichtung beim Containerstart:
- LiveKit: Inbound-Trunk fuer die 3CX + Dispatch-Regel auf den Agenten
- speaches: Whisper- und Piper-Modell herunterladen, deutsche Stimme ermitteln
Ergebnis (TTS_MODEL/TTS_VOICE) landet in runtime.json fuer agent.py.
"""
import asyncio
import json
import os
from pathlib import Path

import httpx
from livekit import api

AGENT_NAME = os.getenv("AGENT_NAME", "telefon-assistent")
# IP(s), von denen SIP kommen darf, kommagetrennt (z. B. 3CX-IP und Docker-Gateway)
ALLOWED = sorted(ip.strip() for ip in os.getenv("THREECX_IP", "").split(",") if ip.strip())
SPEACHES = os.getenv("SPEACHES_URL", "http://speaches:8000/v1")
STT_MODEL = os.getenv("STT_MODEL", "Systran/faster-whisper-small")
TRUNK_NAME = "3cx"
RUNTIME_EXTRA = {}
RULE_NAME = f"3cx-{AGENT_NAME}"


async def retry(fn, what, tries=30, delay=4):
    for i in range(tries):
        try:
            return await fn()
        except Exception as e:  # noqa: BLE001
            print(f"[setup] warte auf {what} ({i + 1}/{tries}): {e}")
            await asyncio.sleep(delay)
    raise RuntimeError(f"{what} nicht erreichbar")


async def setup_livekit():
    if not ALLOWED:
        raise SystemExit("[setup] THREECX_IP fehlt")
    lk = api.LiveKitAPI()  # nutzt LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET
    try:
        trunks = await retry(
            lambda: lk.sip.list_sip_inbound_trunk(api.ListSIPInboundTrunkRequest()), "LiveKit"
        )
        existing = [t for t in trunks.items if t.name == TRUNK_NAME]
        keep = None
        for t in existing:
            if keep is None and sorted(t.allowed_addresses) == ALLOWED:
                keep = t
                continue
            delete = getattr(lk.sip, "delete_trunk", None) or lk.sip.delete_sip_trunk
            await delete(api.DeleteSIPTrunkRequest(sip_trunk_id=t.sip_trunk_id))
            print(f"[setup] alten Trunk {t.sip_trunk_id} ({list(t.allowed_addresses)}) geloescht")
        if keep is None:
            t = await lk.sip.create_sip_inbound_trunk(
                api.CreateSIPInboundTrunkRequest(
                    trunk=api.SIPInboundTrunkInfo(
                        name=TRUNK_NAME,
                        numbers=[],  # jede gewaehlte Nummer annehmen ...
                        allowed_addresses=ALLOWED,  # ... aber nur von diesen IPs
                    )
                )
            )
            print(f"[setup] Inbound-Trunk angelegt: {t.sip_trunk_id} erlaubt: {ALLOWED}")
        else:
            print(f"[setup] Inbound-Trunk existiert, erlaubt: {ALLOWED}")

        # Ausgehender Trunk zur 3CX (fuer Weiterleitung im Modus "dial")
        if (os.getenv("TRANSFER_MODE") or "dial").lower() == "dial":
            ziel = os.getenv("THREECX_ADDRESS") or ALLOWED[0]
            outs = await lk.sip.list_sip_outbound_trunk(api.ListSIPOutboundTrunkRequest())
            out = next((t for t in outs.items if t.name == "3cx-out" and t.address == ziel), None)
            for t in outs.items:
                if t.name == "3cx-out" and t is not out:
                    delete = getattr(lk.sip, "delete_trunk", None) or lk.sip.delete_sip_trunk
                    await delete(api.DeleteSIPTrunkRequest(sip_trunk_id=t.sip_trunk_id))
            if out is None:
                out = await lk.sip.create_sip_outbound_trunk(
                    api.CreateSIPOutboundTrunkRequest(
                        trunk=api.SIPOutboundTrunkInfo(
                            name="3cx-out",
                            address=ziel,
                            numbers=[os.getenv("OUTBOUND_FROM", "6666")],
                        )
                    )
                )
                print(f"[setup] Ausgehender Trunk angelegt: {out.sip_trunk_id} -> {ziel}")
            else:
                print(f"[setup] Ausgehender Trunk existiert: {out.sip_trunk_id} -> {ziel}")
            RUNTIME_EXTRA["OUTBOUND_TRUNK_ID"] = out.sip_trunk_id

        rules = await lk.sip.list_sip_dispatch_rule(api.ListSIPDispatchRuleRequest())
        if not any(r.name == RULE_NAME for r in rules.items):
            r = await lk.sip.create_sip_dispatch_rule(
                api.CreateSIPDispatchRuleRequest(
                    dispatch_rule=api.SIPDispatchRuleInfo(
                        name=RULE_NAME,
                        rule=api.SIPDispatchRule(
                            dispatch_rule_individual=api.SIPDispatchRuleIndividual(room_prefix="call-")
                        ),
                        trunk_ids=[],
                        room_config=api.RoomConfiguration(
                            agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)]
                        ),
                    )
                )
            )
            print(f"[setup] Dispatch-Regel angelegt: {r.sip_dispatch_rule_id}")
        else:
            print("[setup] Dispatch-Regel existiert")
    finally:
        await lk.aclose()


def _items(data):
    return data.get("data", data) if isinstance(data, dict) else data


async def setup_speaches() -> dict:
    out = {}
    async with httpx.AsyncClient(base_url=SPEACHES, timeout=600) as c:
        async def ping():
            (await c.get("/models")).raise_for_status()

        await retry(ping, "speaches")

        r = await c.post(f"/models/{STT_MODEL}")
        print(f"[setup] STT {STT_MODEL}: HTTP {r.status_code}")

        if (os.getenv("TTS_PROVIDER") or "").lower() == "murf":
            print("[setup] TTS ueber Murf, speaches-TTS wird uebersprungen")
            return out
        tts_base = os.getenv("TTS_BASE_URL")
        if tts_base and tts_base.rstrip("/") != SPEACHES.rstrip("/"):
            print(f"[setup] externer TTS-Server {tts_base}, speaches-TTS wird uebersprungen")
            return out

        tts_model = os.getenv("TTS_MODEL")
        if not tts_model:
            reg = _items((await c.get("/registry", params={"task": "text-to-speech"})).json())
            ids = [m.get("id", "") for m in reg]
            de = [i for i in ids if "de_DE" in i]
            print(f"[setup] deutsche TTS-Modelle in der Registry: {de}")
            tts_model = next((i for i in de if "thorsten" in i and "medium" in i), None) or (de[0] if de else None)
            if not tts_model:
                raise SystemExit("[setup] kein deutsches TTS-Modell gefunden, TTS_MODEL setzen")
        r = await c.post(f"/models/{tts_model}")
        print(f"[setup] TTS {tts_model}: HTTP {r.status_code}")
        out["TTS_MODEL"] = tts_model

        if not os.getenv("TTS_VOICE"):
            raw = (await c.get("/audio/voices")).json()
            print(f"[setup] Stimmen (roh): {str(raw)[:500]}")
            voices = raw.get("voices", raw.get("data", [])) if isinstance(raw, dict) else raw
            voice = None
            for v in voices:
                if isinstance(v, str):
                    voice = voice or v
                    continue
                vid = v.get("voice_id") or v.get("name") or v.get("id")
                if (v.get("model_id") or v.get("model")) == tts_model:
                    voice = vid
                    break
                voice = voice or vid
            print(f"[setup] Stimme: {voice}")
            if voice:
                out["TTS_VOICE"] = voice
    return out


async def main():
    await setup_livekit()
    runtime = await setup_speaches()
    runtime.update(RUNTIME_EXTRA)
    Path(__file__).with_name("runtime.json").write_text(json.dumps(runtime, indent=2))
    print(f"[setup] fertig: {runtime}")


if __name__ == "__main__":
    asyncio.run(main())
