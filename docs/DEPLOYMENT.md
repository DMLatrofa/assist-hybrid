# Deploy on a CPU host

Start with the [simulated home](../README.md#try-it-without-home-assistant). The following steps create a separate deployment that can control actual devices. Keep your existing assistant as the default until you have checked the new pipeline.

## 1. Prepare the host

Use a Linux x86-64 host with Docker Engine, Compose v2 with `--wait` support, Bash and OpenSSL. Run as a regular user with access to Docker. The default container limits are four CPUs and 8 GB of memory. Allow additional memory during compilation and several gigabytes of free disk for images and model caches. These settings are a starting point for the reference system.

Prepare a Home Assistant long-lived access token for a dedicated account. The agent reads registries, exposed entities, script definitions and the Home Assistant clock. Some registry operations require additional permissions. Treat the token as a key to the home. Keep the service on a trusted network.

From the checkout root, run `./hybrid init`. Paste the token into the hidden prompt. This creates a private directory under `script-agent/.deployment` with the Home Assistant token, an independent dashboard password and an empty provider credentials file. It also creates `script-agent/cpu.env`. Keep both out of version control.

Edit `script-agent/cpu.env` before starting. Set `SCRIPT_AGENT_HASS_API` to the URL reachable **from the container**, including the trailing `/api`. For example, replace the documentation address in `http://192.0.2.10:8123/api` with the private address of your Home Assistant server. Prefer HTTPS with a trusted certificate. Loopback inside Docker points to the container itself.

| Setting | Default | Purpose |
| --- | --- | --- |
| `SCRIPT_AGENT_WEB_PORT` | `15026` | Dashboard on host loopback |
| `SCRIPT_AGENT_WYOMING_BIND` | `127.0.0.1` | Change to the Docker host's private IP for a separate HA machine |
| `SCRIPT_AGENT_WYOMING_PORT` | `10526` | Port the bridge will use |
| `SCRIPT_AGENT_ALLOW_MODEL_DOWNLOAD` | `true` | Allow the initial local Gemma download |
| `INSTALL_ITALIAN_SPEECH` | `false` | Provision Italian speech models at startup |

Restrict Wyoming to the Home Assistant host using network rules that apply to Docker-published ports. This protocol carries commands without dashboard authentication. Keep the dashboard on loopback. For remote administration use an SSH tunnel, for example `ssh -L 15026:127.0.0.1:15026 user@docker-host`.

## 2. Choose a speech path

**Existing speech recognition**. Leave the installer off. Keep the existing Home Assistant speech-to-text engine in the new pipeline. This is the simplest starting point for English.

**Reference Italian setup**. Before the first start, set the following values in `script-agent/cpu.env`. Replace both example IP addresses. Run an Italian Wyoming Piper voice and a local Wyoming recognizer such as Whisper separately.

```dotenv
SCRIPT_AGENT_WITH_PARAKEET=true
INSTALL_ITALIAN_SPEECH=true
PIPER_IP=192.168.10.20
PIPER_PORT=10200
WYOMING_STT=tcp://192.168.10.21:10300
```

The [installer](../script-agent/src/provision.py) downloads Parakeet TDT 0.6B v3 int8, Vosk small Italian and its native runtime. It verifies the downloads, asks Piper to synthesize two short Italian prompts and stores the resulting assets in the data volume. These are synthetic samples. No voice enrollment is needed. The downloads have their own licenses and terms.

On an existing volume the installer keeps the current provider configuration. First select a primary Wyoming STT endpoint in **Settings** and save. Changing `WYOMING_STT` alone cannot overwrite saved settings. The Italian models are optional. If you skip them, keep using your existing STT engine.

## 3. Start and check

```sh
./hybrid up
./hybrid status
cat script-agent/.deployment/admin-token
```

The first build compiles llama.cpp. The local tool provider downloads the configured Gemma GGUF from Hugging Face when needed. Use the printed password with any username at [the local dashboard](http://127.0.0.1:15026). Keep the password private.

1. Open **Test**, select `en` and ask “What time is it?” Check the result against the Home Assistant clock. A correct answer verifies the clock connection independently of speech recognition.
2. Check the script catalog and **Names**. Review which scripts and target entities are exposed to Assist in Home Assistant. The agent can display inventory entries that are unavailable for control.
3. Preview a command for a single target. Check the selected script and every target before trying it by voice. The dedicated **Allow execution** button in alias verification runs a real action.
4. Use **Diagnostics** to compare timings. Voice debugging is optional. While active it can retain requests from everyone on the pipeline in memory, up to 100 clips for at most 24 hours. Notify household members first and disable it after testing.

## 4. Connect Assist

Copy the [script_agent_bridge directory](../home-assistant/custom_components/script_agent_bridge) into `/config/custom_components/` on Home Assistant. Back up any existing copy before replacing it. Restart Home Assistant Core during a suitable maintenance window.

Add **Script Agent audio bridge** from the integrations page. Enter the Docker host's private address and **10526**, or your chosen Wyoming port. Create a separate Assist pipeline and select the bridge conversation entity. For Italian speech through Hybrid, also select its STT entity and an Italian TTS voice. To start with English, use an English STT and TTS pair. Keep the same chat open for follow-up questions.

The bridge carries the session ID and correlates audio with the transcript when both stages use it. Voice changes to aliases require an authenticated Home Assistant administrator and explicit confirmation. A satellite without that user context cannot grant itself access.

## 5. Adapt the controls

The [script blueprints](../script-agent/blueprints) show how to declare script parameters. Start with one script in a test area. Review its selectors and restrict the allowed destinations in the script itself. Expose that script and the intended entities to Assist. Refresh the catalog after editing a script.

Use **Aliases and verification** to assign alternate names or choose a room's main light. In the room setup chat try “Show settings”. A shared room name should resolve to exactly one authorized light. Keep wall relays separate from smart bulbs. For a pair of lights that always operate together, expose a single group and check its members.

The [demo catalog](../script-agent/src/demo.py) shows a working example with one lamp, an on/off script and two language aliases. The reference rules in [named devices](../script-agent/src/named_devices.py), [room heating](../script-agent/src/room_heating.py) and [light levels](../script-agent/src/light_levels.py) expect specific example IDs and script fields. Adapt those mappings and their tests to your own installation before relying on advanced shortcuts. A spoken alias alone cannot authorize an arbitrary device. Rebuild with `./hybrid up` after source changes.

## 6. Optional providers

Start in local mode. Hybrid mode can use a separate API for general questions. API mode needs both a tool provider and a chat provider. Configure endpoints and models under **Settings**. Supply credentials privately in `script-agent/.deployment/provider-credentials.json`. Each entry has an endpoint matching the selected profile and an API key. Replace these placeholders locally.

```json
{
  "chat": {
    "endpoint": "https://provider.example/v1",
    "api_key": "replace-locally"
  }
}
```

Other supported roles are `tools`, `chat_fallback`, `stt_primary` and `stt_fallback`. Review the data each provider receives. Cloud transcription can send speech outside the home. An audio fallback may send both turns after an unsuccessful clarification. The optional DeepSeek home context setting can share spoken names and outcomes. Leave external profiles disabled for local-only processing.

To apply provider changes, recreate just this service. This clears active conversations and in-memory recordings.

```sh
docker compose --env-file script-agent/cpu.env -f script-agent/compose.cpu.yaml up -d --force-recreate --wait
```

## Backup and recovery

Run `./hybrid backup` to briefly stop this service, create a private settings archive in `script-agent/backups/` and start it again if it was running. Use a maintenance window. Archives include saved provider settings, overrides, the alias chat policy and supported instruction files. Protect archives because these files can describe your home. Store credentials, environment files and Home Assistant backups separately. Models, runtime sessions and recordings are excluded.

Restore to an **empty** volume. On another host initialize the checkout first, set the deployment values, copy the archive into `script-agent/backups/` and build the image. Use the actual archive basename below.

```sh
docker compose --env-file script-agent/cpu.env -f script-agent/compose.cpu.yaml build
COMPOSE_PROJECT_NAME=hybrid-recovery ./hybrid restore settings-20260101T120000Z.zip
```

Keep using the recovery project name when starting or managing it. Choose unused host ports and check the restored configuration before starting a second instance. Run `./hybrid stop` to stop the default deployment without removing its data.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Startup waits for a model | Check disk space, the Hugging Face download and the container memory limit. |
| Dashboard works but Assist cannot connect | Check the private bind address, bridge host, published port and firewall. |
| A room shortcut asks for clarification | Check script fields, entity exposure, group membership and duplicate room aliases. |
| Speech setup fails | Check both Wyoming endpoints, the Italian Piper voice and the saved primary STT provider. |
| Secret file permission error | Run initialization and builds as the same user. Check the UID and GID in `cpu.env`. |

For local diagnosis use `docker compose --env-file script-agent/cpu.env -f script-agent/compose.cpu.yaml logs --tail 60`. Redact private information before sharing logs.
