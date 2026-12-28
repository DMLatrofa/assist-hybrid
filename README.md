# Assist Hybrid

[![Docker CPU](https://github.com/DMLatrofa/assist-hybrid/actions/workflows/docker.yml/badge.svg)](https://github.com/DMLatrofa/assist-hybrid/actions/workflows/docker.yml)

A local-first conversation agent for Home Assistant. Try it in English or Italian with a simulated home before connecting your own devices. **English and Italian use the same local speech stack** with a shared Parakeet model, language-specific Vosk checks and Wyoming fallback.

**Choose how to run it.** Start with local Gemma or sign in with ChatGPT from the dashboard. Under **Settings → Provider profiles**, choose conversation and script tool calling independently. New ChatGPT profiles use GPT-6 Luna with low reasoning effort. You can keep voice recognition local or configure DeepSeek and OpenAI speech APIs with separate keys. [ChatGPT and speech setup](docs/CLOUD.md).

New ChatGPT tool profiles use **Hybrid improved** by default. When the usual routing cannot resolve an eligible English or Italian home request, this policy can send ChatGPT your allowed devices, aliases and available actions. Hybrid validates each proposal locally. Review sharing or select **Standard** under [ChatGPT home catalog](docs/CLOUD.md#chatgpt-home-catalog).

## Start with the dashboard

On a Linux x86-64 Docker host, clone this repository and run `./hybrid setup`. Open the temporary link shown in the terminal. Configure Home Assistant, CPU limits, credentials and the speech stack in the browser. Run `./hybrid up`, then open [My home](http://127.0.0.1:15026/house) with your dashboard password. New installations offer automatic discovery with either the published image or a local build. Review your Assist exposure in Home Assistant before connecting a microphone. Existing manual profiles retain their selection. [Deployment instructions](docs/DEPLOYMENT.md) cover remote access, speech services and bridge installation.

Hybrid reads supported devices, areas and aliases exposed to Assist. Use **My home** for exceptions such as extra names, exclusions and a preferred light in an ambiguous room. Preview the result without operating devices. One room can have a main light, a radiator and sensors with the same name. The [home profile guide](docs/HOME.md) walks through a complete example. A script-only installation can keep its existing routing.

**Prebuilt image** · [v1.2.0 with SHA-256 checksum](https://github.com/DMLatrofa/assist-hybrid/releases/tag/v1.2.0) · `ghcr.io/dmlatrofa/assist-hybrid:v1.2.0`. The installer can use this image directly for UID and GID 1000. Other accounts build a matching image from source for access to private files.

## Try it without Home Assistant

On Linux x86-64 with Docker Compose v2 and Python 3, run these commands from the repository root. The first build compiles llama.cpp. The demo uses a simulated Home Assistant, a fixed clock and a stand-in model, with no model downloads or cloud credentials.

```sh
git clone https://github.com/DMLatrofa/assist-hybrid.git
cd assist-hybrid
docker compose -f compose.demo.yaml up --build --wait
docker compose -f compose.demo.yaml exec -T demo cat /data/admin-token | python3 smoke.py
```

To use the prebuilt archive, download both assets from the release, run `sha256sum -c SHA256SUMS` and `docker load -i assist-hybrid-linux-amd64.tar.gz`. Export `SCRIPT_AGENT_CPU_IMAGE=ghcr.io/dmlatrofa/assist-hybrid:v1.2.0` and replace `--build` above with `--no-build`.

Open [the demo](http://127.0.0.1:15006). Use any username and the password shown locally by `docker compose -f compose.demo.yaml exec -T demo cat /data/admin-token`. Choose **Test**, keep the language set to **en**, and try “What time is it?” or “Turn on the kitchen light”. The fixture clock reads 12:34. Try “Switch off the cooking area light” to check the second English alias on a fresh demo volume. The test only previews a command for a simulated bulb. The smoke test also checks Italian with language code `it`.

Stop it with `docker compose -f compose.demo.yaml down`. Include `-v` only if you want to erase the demo volume.

## What runs where

An ESPHome voice satellite or the Home Assistant Companion App sends a request to Assist. The optional bridge keeps track of the conversation and links each transcript to its audio. The active home profile checks fresh Assist exposure and sends fixed service calls for matching devices or selected scripts. The separate script routing mode maps commands to configured Home Assistant scripts.

| Feature | English | Italian |
| --- | --- | --- |
| Demo clock and kitchen light preview | Yes | Yes |
| Room setup chat and named primary lights | Yes | Yes |
| Speech input | Parakeet, Vosk US English, Wyoming | Parakeet, Vosk Italian, Wyoming |
| Light and radiator status | Yes | Yes |
| Direct light and heating commands | My home | My home |
| Brightness, named colors and compound actions | My home | My home |

The dashboard and guides are in English. **Italian is also supported**, including native command vocabulary, clarifications and speech tests. Some specialist responses and the spoken alias test remain in Italian. English compound commands may still need clarification. Choose the correct language in each Assist pipeline.

Try “Which lights are on?” or “Which radiators are on?” in a connected pipeline. In My home these questions read selected, exposed devices. A light group counts once. An unavailable target can prevent a complete answer. “Which radiators are heating?” distinguishes active heating from a thermostat waiting for the temperature to drop. Dashboard previews can read live state.

### Follow-ups and multi-room heating

When a status answer lists active devices, Assist can listen for one more turn. The list expires after 60 seconds and stays in the same conversation on the same device. The assistant checks the targets again before acting. Newly activated lights are excluded from a follow-up. If a target is missing or a room has several matching lights, ask again or name the device explicitly.

| English | Italian |
| --- | --- |
| Which lights are on? → Turn them all off | Che luci sono accese? → Spegnile tutte |
| Which radiators are on? → Turn off only the one in the study | Che termosifoni sono accesi? → Spegni solo quello dello studio |
| Turn off all lights | Spegni tutte le luci |
| Turn off the heating | Spegni il riscaldamento |
| Turn on the light and heating in the study | Accendi luce e riscaldamento in studio |
| Turn on heating everywhere | Accendi il riscaldamento in tutte le stanze |
| Turn on heating in the study, bedroom, living room and hallway | Accendi il riscaldamento in studio, camera, salone e corridoio |
| Turn off everything | Spegni tutto |

**These direct commands run immediately on a connected setup.** With My home active, “Turn off everything” covers selected lights and heating. The start temperature applies only when switching on a previously off thermostat. An explicit temperature takes priority. A successful response means Home Assistant accepted the calls. Physical valves can take longer to react. Preview the targets first.

### Reference installation

The everyday setup uses a Debian 13 VM on Proxmox with 6 x86-64 vCPUs and about 14 GB of shared RAM. Home Assistant OS runs in a separate VM. A desk-mounted ESP32 handles wake-word detection. The same assistant is available from the phone.

- Known commands can skip model inference. This installation uses ChatGPT with Luna Low for conversation and unresolved commands. The local Gemma profile remains available.
- Parakeet transcribes English and Italian. Vosk provides a second reading for selected short commands. Wyoming Whisper handles fallback and Piper speaks the response.
- Optional API providers can answer general questions or revisit a failed clarification. The local profile works without an API key.
- A separate [Alexa skill](docs/ALEXA.md) can route Echo requests to the same assistant.

## Connect your own home

Follow the [deployment and recovery guide](docs/DEPLOYMENT.md) for a separate CPU installation, a first read-only check, the optional speech stack and settings backups. Start with a new Assist pipeline. Device IDs, scripts, aliases and credentials belong to your installation.

The [Home Assistant bridge](home-assistant/custom_components/script_agent_bridge), [sample scripts](script-agent/blueprints) and [CPU Compose file](script-agent/compose.cpu.yaml) are included. Compose can start Whisper and Piper. Home Assistant and the optional Alexa gateway run separately. No household audio, model weights or access tokens are distributed.

## Checks

GitHub Actions builds the CPU image with and without Parakeet and runs the Python suite in both images. It exercises HTTP and Wyoming against a simulated home, restarts the container, checks persistence and restores settings into a fresh volume. To repeat the demo checks locally after building the demo image, run `./check-compose`. This creates and removes its own temporary Compose project.

## License and credits

Copyright 2026 Domenico Mattia Latrofa for original contributions and modifications. Distributed under the [Apache License 2.0](LICENSE).

Assist Hybrid is an independent project based on [OHF-Voice Script Agent](https://github.com/OHF-Voice/apps). See [NOTICE](NOTICE) for upstream attribution and a list of modified files.
