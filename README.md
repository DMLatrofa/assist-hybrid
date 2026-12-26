# Assist Hybrid

[![Docker CPU](https://github.com/DMLatrofa/assist-hybrid/actions/workflows/docker.yml/badge.svg)](https://github.com/DMLatrofa/assist-hybrid/actions/workflows/docker.yml)

A local-first conversation agent for Home Assistant. Try it in English or Italian with a simulated home before connecting your own devices. Italian includes dedicated speech recognition and multi-turn command handling.

## Try it without Home Assistant

On Linux x86-64 with Docker Compose v2 and Python 3, run these commands from the repository root. The first build compiles llama.cpp. The demo uses a simulated Home Assistant, a fixed clock and a stand-in model, with no model downloads or cloud credentials.

```sh
git clone https://github.com/DMLatrofa/assist-hybrid.git
cd assist-hybrid
docker compose -f compose.demo.yaml up --build --wait
docker compose -f compose.demo.yaml exec -T demo cat /data/admin-token | python3 smoke.py
```

Open [the demo](http://127.0.0.1:15006). Use any username and the password shown locally by `docker compose -f compose.demo.yaml exec -T demo cat /data/admin-token`. Choose **Test**, keep the language set to **en**, and try “What time is it?” or “Turn on the kitchen light”. The fixture clock reads 12:34. The test only previews a command for a simulated bulb. The smoke test also checks Italian with language code `it`.

Stop it with `docker compose -f compose.demo.yaml down`. Include `-v` only if you want to erase the demo volume.

## Credits

Assist Hybrid is an independent project based on [OHF-Voice Script Agent](https://github.com/OHF-Voice/apps). See [NOTICE](NOTICE) and [Apache License 2.0](LICENSE).
