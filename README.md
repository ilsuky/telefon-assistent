# KI-Telefonassistent: 3CX → meloki (LiveKit + Whisper + Ollama + Piper)

```
Amt → 3CX → Generic SIP Trunk → [meloki-Lösung]
   sip (LiveKit SIP) → livekit (+ redis) → agent → speaches (Whisper/Piper) + Ollama/Open WebUI
```

Alles läuft lokal auf der meloki. Ollama/Open WebUI bleiben unverändert, der Agent spricht sie über `meloki-net` an.

## 1. Agent-Image bauen

```bash
cd agent
docker build -t REGISTRY/telefon-assistent:0.1 .
docker push REGISTRY/telefon-assistent:0.1
```
Die meloki erwartet eine Image-URI, also in eine Registry pushen, die sie erreicht (z. B. ghcr.io privat, Harbor, GitLab).

## 2. meloki-Lösung anlegen

AdminPack → Lösungen → Neue Lösung → Name `telefon-assistent`, dann die 5 Container aus
`meloki-compose.yaml` per „Lösung hinzufügen“ eintragen (Image, Ports, Volumes, Umgebungsvariablen).
Im letzten Schritt (Compose-Vorlage) prüfen, dass alles wie in der Referenz aussieht.

Vorher ermitteln:
- **Containername von Ollama / Open WebUI** in meloki (für `LLM_BASE_URL`)
- **LAN-IP der meloki** (`MELOKI_IP`) und **IP der 3CX** (`THREECX_IP`)
- Key + Secret erzeugen: `openssl rand -hex 32`

Beim ersten Start legt der Agent automatisch den SIP-Trunk und die Dispatch-Regel in LiveKit an und lädt
Whisper + eine deutsche Piper-Stimme in speaches (Log des `agent`-Containers zeigt, was gewählt wurde).

## 3. 3CX einrichten

1. **SIP-Trunks → Add → Generic SIP Trunk**
   - Registrar/Server: `MELOKI_IP`, Port 5060, UDP
   - Keine Registrierung, keine Authentifizierung (IP-basiert)
   - Codecs: G.711 A-law / µ-law (PCMA/PCMU)
2. **Outbound Rule**: Anrufe an `800` (Länge 3) → Trunk „meloki-KI“, Ziffern unverändert.
3. **Test**: Von einer internen Nebenstelle `800` wählen.
4. **Live schalten**: Im Digital Receptionist / in der Eingangsregel als Ziel die externe Nummer `800`
   (bzw. eine Nebenstelle mit Weiterleitung auf `800`) setzen.

## 4. Was du anpassen solltest

- `SYSTEM_PROMPT` (Env) oder `PROMPT` in `agent.py`: Firmenwissen, Öffnungszeiten, Zuständigkeiten
- Für echtes Firmenwissen: LLM über **Open WebUI** laufen lassen (Modell mit angehängter Wissenssammlung)
- `STT_MODEL`: `Systran/faster-whisper-medium` erkennt besser, ist auf CPU aber langsamer

## Offene Punkte / zuerst testen

| Punkt | Warum |
|---|---|
| **Portbereich & UDP** in meloki | Wizard dokumentiert nur einzelne Portweiterleitungen. RTP-Range ggf. im Compose-Template eintragen. Klappt das nicht: SECUDOS fragen (alternativ `network_mode: host` für den `sip`-Container). |
| **GPU für speaches** | `deploy` wird von meloki verwaltet → GPU-Reservierung evtl. nicht selbst setzbar. CPU-Image mit `small` funktioniert, ist aber langsamer. Bei SECUDOS nach GPU-Freigabe fragen, dann `latest-cuda`. |
| **Weiterleitung (SIP REFER)** | Muss die 3CX vom Trunk akzeptieren. Falls nicht: Ziel als `sip:<nebenstelle>@THREECX_IP` testen bzw. über Outbound-Trunk + Warm Transfer lösen. |
| **Tool-Aufrufe** | Kleine Modelle rufen Tools (weiterleiten/auflegen) unzuverlässig auf. `qwen2.5:7b` oder größer nehmen. |
| **Latenz** | Ziel < 1,5 s. Größter Hebel: GPU für Whisper, kleines schnelles LLM. |

## Rechtliches

- Der Agent nennt sich zu Beginn als KI-Assistent (Transparenzpflicht EU AI Act) – nicht entfernen.
- Wird transkribiert/geloggt: DSGVO-Hinweis und Löschkonzept. Raumnamen enthalten die Rufnummer (Logs).
