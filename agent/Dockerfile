FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agent.py setup_sip.py entrypoint.sh ./
# Modelldateien der Plugins (Silero VAD) schon im Image ablegen
RUN python agent.py download-files || true
RUN chmod +x entrypoint.sh
CMD ["./entrypoint.sh"]
