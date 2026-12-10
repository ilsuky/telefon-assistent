#!/bin/sh
set -e
python setup_sip.py
exec python agent.py start
