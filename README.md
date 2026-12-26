# Assist Hybrid

[![Docker CPU](https://github.com/DMLatrofa/assist-hybrid/actions/workflows/docker.yml/badge.svg)](https://github.com/DMLatrofa/assist-hybrid/actions/workflows/docker.yml)

A local-first conversation agent for Home Assistant. Try it in English or Italian with a simulated home before connecting your own devices. **English and Italian use the same local speech stack** with a shared Parakeet model, language-specific Vosk checks and Wyoming fallback.

## Try it without Home Assistant

On Linux x86-64 with Docker Compose v2 and Python 3, run these commands from the repository root. The first build compiles llama.cpp. The demo uses a simulated Home Assistant, a fixed clock and a stand-in model, with no model downloads or cloud credentials.

```sh
git clone https://github.com/DMLatrofa/assist-hybrid.git
cd assist-hybrid
docker compose -f compose.demo.yaml up --build --wait
docker compose -f compose.demo.yaml exec -T demo cat /data/admin-token | python3 smoke.py
```

Open [the demo](http://127.0.0.1:15006). Use any username and the password shown locally by `docker compose -f compose.demo.yaml exec -T demo cat /data/admin-token`. Choose **Test**, keep the language set to **en**, and try “What time is it?” or “Turn on the kitchen light”. The fixture clock reads 12:34. Try “Switch off the cooking area light” to check the second English alias on a fresh demo volume. The test only previews a command for a simulated bulb. The smoke test also checks Italian with language code `it`.

Stop it with `docker compose -f compose.demo.yaml down`. Include `-v` only if you want to erase the demo volume.

## What runs where

An ESPHome voice satellite or the Home Assistant Companion App sends a request to Assist. The optional bridge keeps track of the conversation and links each transcript to its audio. Assist Hybrid checks the requested action against the Home Assistant catalog and the fields on exposed scripts. Home Assistant runs the script and returns the result.

| Feature | English | Italian |
| --- | --- | --- |
| Demo clock and kitchen light preview | Yes | Yes |
| Room setup chat and named primary lights | Yes | Yes |
| Speech input | Parakeet, Vosk US English, Wyoming | Parakeet, Vosk Italian, Wyoming |
| Light and radiator status | Yes | Yes |
| Short heating commands | Validated room scripts | Validated room scripts |
| Heating, colors, compound commands and follow-up corrections | Model and script dependent | Dedicated rules for the reference setup |

The dashboard and guides are in English. **Italian is also supported**, including native command vocabulary, clarifications and speech tests. Some specialist responses and the spoken alias test remain in Italian. English compound commands may still need clarification. Choose the correct language in each Assist pipeline.

Try “Which lights are on?” or “Which radiators are on?” in a connected pipeline. These questions only read currently exposed devices. A light group counts once, and unavailable devices are reported separately. “Which radiators are heating?” distinguishes active heating from a thermostat waiting for the temperature to drop. The dashboard test previews these queries without reading your home.

### Reference installation

The everyday setup uses a Debian 13 VM on Proxmox with 6 x86-64 vCPUs and about 14 GB of shared RAM. Home Assistant OS runs in a separate VM. A desk-mounted ESP32 handles wake-word detection. The same assistant is available from the phone.

- Local Gemma handles tool requests. Known commands can skip model inference.
- Parakeet transcribes English and Italian. Vosk provides a second reading for selected short commands. Wyoming Whisper handles fallback and Piper speaks the response.
- Optional API providers can answer general questions or revisit a failed clarification. The local profile works without an API key.
- A separate [Alexa skill](docs/ALEXA.md) can route Echo requests to the same assistant.

## Connect your own home

Follow the [deployment and recovery guide](docs/DEPLOYMENT.md) for a separate CPU installation, a first read-only check, the optional speech stack and settings backups. Start with a new Assist pipeline. Device IDs, scripts, aliases and credentials belong to your installation.

The [Home Assistant bridge](home-assistant/custom_components/script_agent_bridge), [sample scripts](script-agent/blueprints) and [CPU Compose file](script-agent/compose.cpu.yaml) are included. Home Assistant, Whisper, Piper and the optional Alexa gateway run separately. No household audio, model weights or access tokens are distributed.

## Checks

GitHub Actions builds the CPU image and runs the Python suite. It exercises HTTP and Wyoming against a simulated home, restarts the container, checks persistence and restores settings into a fresh volume. To repeat the demo checks locally after building the demo image, run `./check-compose`. This creates and removes its own temporary Compose project.

## License and credits

Copyright 2026 Domenico Mattia Latrofa for original contributions and modifications. Distributed under the [Apache License 2.0](LICENSE).

Assist Hybrid is an independent project based on [OHF-Voice Script Agent](https://github.com/OHF-Voice/apps). See [NOTICE](NOTICE) for upstream attribution and a list of modified files.
