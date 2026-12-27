# Deploy on a CPU host

Start with the [simulated home](../README.md#try-it-without-home-assistant). The following steps create a separate deployment that can control actual devices. Keep your existing assistant as the default until you have checked the new pipeline.

## Browser setup

Use Linux x86-64, Python 3.11 or newer, Bash, Docker Compose v2 with `--wait`, curl and sha256sum. Use a regular user with access to Docker. Start from the checkout root.

```sh
./hybrid setup
```

Open the single-use address printed on the terminal. It listens only on 127.0.0.1 for up to 15 minutes. On a remote host, first forward both local ports with `ssh -L 15025:127.0.0.1:15025 -L 15026:127.0.0.1:15026 user@docker-host`. Keep that connection open while configuring. Treat the temporary link as a password.

1. Enter a reachable Home Assistant URL and access token. Prefer HTTPS. Choose a dashboard password of at least 32 ASCII characters with no leading or trailing spaces. If HA runs elsewhere, set the bridge bind address to the **Docker host's** private IP. Restrict its ports to the Home Assistant host.
2. Review **Assist discovery**. New setups offer automatic control of supported entities exposed to Assist, including exposed scripts. Check the [discovery guide](HOME.md) before connecting. For an empty initial selection, clear the discovery checkbox. Select managed services, existing Wyoming servers or skip speech installation. Managed mode starts [multilingual Whisper](https://github.com/OHF-Voice/wyoming-faster-whisper) on the internal network and [Piper](https://github.com/OHF-Voice/wyoming-piper) for the selected languages. The default published Piper ports are 10226 for Italian and 10227 for English. These are unauthenticated Wyoming ports. Use a trusted network and never forward them on a router.
3. Review the CPU and memory limits. The published image uses UID and GID 1000. Other users get a local build. The optional key fields save credentials only. Configure the matching provider endpoints and models under **Settings**.
4. Save, then run `./hybrid up`. This downloads the requested images and models. The launcher can load the release archive after checking SHA-256 if the registry is unavailable. The dashboard never has Docker socket access.
5. Sign into [My home](http://127.0.0.1:15026/house) with any username and your dashboard password. Follow the [profile guide](HOME.md). Then proceed to section 4 to connect Assist. Installing the bridge and exposing devices remain Home Assistant administration steps.

Rerun the installer to edit the standard deployment. It replaces the generated environment file. Do not mix it with a custom secrets directory or hand-maintained environment file. Use `./hybrid stop` before switching voice services so previous containers stop. Running `./hybrid up` recreates the containers and clears in-memory conversations and debug audio. Managed and external setup update the local address when Wyoming is already selected. **Keep saved recognition engine and fallback** leaves any saved speech APIs active. **Switch to local Wyoming recognition** applies once per data volume, disables cloud speech fallback and changes API-only mode to Hybrid while preserving conversation and tool providers. Verify both speech roles in **Settings** after startup. Skipping provisioning keeps installed models and existing provider choices. Select a different STT entity in HA to bypass the speech pipeline.

### Reference setup

The reference installation uses a six-vCPU Debian VM for Hybrid, a separate Home Assistant instance and an ESPHome desk satellite. The Companion App can use the same Assist pipeline. Parakeet runs two separate passes with four CPU threads. Vosk checks short commands against the local catalog. Wyoming connects the fallback recognizer and Piper. Remote providers are optional. Four threads improved median decoding time on that VM, but high CPU contention can increase latency.

The reference home uses existing Home Assistant scripts for room heating, light groups and timed actions. The public image includes the script adapter and an automatic device profile for other homes. Configure each home's automations and exposure in Home Assistant. Personal device mappings, credentials and voice samples are not included. Alexa is optional and is outside this Docker release.

## 1. Prepare the host manually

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
| `INSTALL_ENGLISH_SPEECH` | `false` | Provision English speech models at startup |
| `INSTALL_ITALIAN_SPEECH` | `false` | Provision Italian speech models at startup |

Restrict Wyoming to the Home Assistant host using network rules that apply to Docker-published ports. This protocol carries commands without dashboard authentication. Keep the dashboard on loopback. For remote administration use an SSH tunnel, for example `ssh -L 15026:127.0.0.1:15026 user@docker-host`.

## 2. Choose a speech path

For the simplest installation, leave both speech flags off and use your existing speech recognition service in Home Assistant.

**Local English and Italian**. Enable either or both languages in `script-agent/cpu.env`. The two languages share the Parakeet TDT 0.6B v3 int8 weights and a multilingual Wyoming recognizer such as Whisper. Each language needs its own Wyoming Piper voice for the initial setup. Use private addresses reachable from the container. The following example runs the two voices on different ports.

```dotenv
SCRIPT_AGENT_WITH_PARAKEET=true
INSTALL_ENGLISH_SPEECH=true
PIPER_EN_IP=192.168.10.20
PIPER_EN_PORT=10201
INSTALL_ITALIAN_SPEECH=true
PIPER_IP=192.168.10.20
PIPER_PORT=10200
WYOMING_STT=tcp://192.168.10.21:10300
```

For English only, leave `INSTALL_ITALIAN_SPEECH=false` and omit the Italian Piper address. For Italian only, leave `INSTALL_ENGLISH_SPEECH=false` and omit the English Piper address. The flags provision files on startup. Turning a flag off leaves previously installed assets in place. To bypass the local stack, select a different STT entity in the Assist pipeline.

Managed installations check both Parakeet introductions with four locally synthesized variations of a kitchen light request. Only the recognizer sees this test. No action reaches Home Assistant. If either introduction fails, the installer tries a new pair up to six times in total. A failed calibration stops provisioning before the pair becomes active. Check the managed Piper voices and restart the service to retry. Existing introductions are reused on restart. External Piper services only receive requests for the introductions. The check covers a sample of speech and cannot guarantee accuracy on every voice.

The [installer](../script-agent/src/provision.py) checks the downloads and asks Piper to generate two short introductions per language. No enrollment or household recordings are needed. It verifies the shared weights on restart and reuses the prompts. Existing Italian installations keep the original model directory. The Vosk workers load separate [small models](https://alphacephei.com/vosk/models) for US English 0.15 and Italian 0.22. External models and dependencies have their own licensing terms.

For a manual deployment, select a local Wyoming primary STT in **Settings** first. Changing `WYOMING_STT` alone in manual mode leaves the saved endpoint in effect. Use a multilingual model on the fallback server and allow the client to choose the language. A fixed-language Whisper instance cannot serve both pipelines.

**How a request is processed**. For eligible mono PCM16 audio at 16 kHz, the bridge passes the pipeline language to the assistant. Parakeet reads requests up to 15 seconds twice with different introductions. For short requests up to five seconds Vosk can corroborate an exact light or heating command from the configured catalog. Conflicting commands require clarification. Audio outside the local fast path or a failed decoder can use the configured Wyoming service. The standalone text demo does not perform speech recognition.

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

Add **Script Agent audio bridge** from the integrations page. Enter the Docker host's private address and **10526**, or your chosen Wyoming port. Create a separate Assist pipeline and select the bridge conversation entity. For bilingual use, create two pipelines, one in English and one in Italian. Select the same bridge STT and conversation entities in both. Choose a matching Piper TTS voice for each. The pipeline language selects the recognizer. Automatic language detection is not required. Keep the same chat open for follow-up questions.

The bridge carries the session ID and correlates audio with the transcript when both stages use it. In script routing mode, voice changes to aliases require an authenticated Home Assistant administrator and explicit confirmation. A satellite without that user context cannot grant itself access.

## 5. Adapt the controls

The [script blueprints](../script-agent/blueprints) show how to declare script parameters. Start with one script in a test area. Review its selectors and restrict the allowed destinations in the script itself. Expose that script and the intended entities to Assist. Refresh the catalog after editing a script.

Use **Aliases and verification** to assign alternate names or choose a room's main light. In the room setup chat try “Show settings”. A shared room name should resolve to exactly one authorized light. Keep wall relays separate from smart bulbs. For a pair of lights that always operate together, expose a single group and check its members.

The [demo catalog](../script-agent/src/demo.py) shows a working example with one lamp, an on/off script and two language aliases. The reference rules in [named devices](../script-agent/src/named_devices.py), [room heating](../script-agent/src/room_heating.py) and [light levels](../script-agent/src/light_levels.py) expect specific example IDs and script fields. For an existing reference-script installation, use the [example bindings](../script-agent/script-bindings.example.json) to map the supported IDs without rebuilding. Keep your complete local copy as `/data/script-bindings.json` in the private data volume, next to the file configured by `SCRIPT_AGENT_OVERRIDES`. Keep the existing script field contracts, area names and access checks. The two hall lights are members of a single group. The second office uses a one-word suffix, a spoken variant and an alternate short transcription. Review these aliases for collisions. A missing file uses the original example values. Invalid files stop startup. Restart the service after editing, then check every affected command in preview.

The settings backup includes this private file. Never commit it or share the backup. A new automatic installation normally needs no bindings file. Use **My home** for exceptions. A saved direct profile takes precedence. On a fresh volume, adding the bindings file opts into the reference script adapter when discovery is enabled and no direct exceptions have been saved.

## 6. Optional providers

See [ChatGPT and speech APIs](CLOUD.md) for plan sign-in, a setup without local model downloads and separate OpenAI and DeepSeek transcription keys.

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

To apply provider changes, recreate the service. This clears active conversations and in-memory recordings.

```sh
docker compose --env-file script-agent/cpu.env -f script-agent/compose.cpu.yaml up -d --force-recreate --wait script-agent
```

## Backup and recovery

Run `./hybrid backup` to briefly stop this service, create a private settings archive in `script-agent/backups/` and start it again if it was running. Use a maintenance window. Archives include saved discovery exceptions, the script routing marker, the home profile, saved provider settings, overrides, the alias chat policy and supported instruction files. Protect archives because these files can describe your home. Store credentials, environment files and Home Assistant backups separately. Models, runtime sessions and recordings are excluded.

New archives record which one-time Wyoming switch has already run. Restoring with the same request ID prevents that switch from overriding a speech API you selected later. Managed setup still configures Wyoming if the primary engine is off in Hybrid mode. Older backups may lack the request ID. Review the speech settings before starting the restored service.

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
| Speech setup fails | Check the Piper endpoint for each enabled language, the Wyoming recognizer and the saved primary STT provider. |
| Secret file permission error | Run initialization and builds as the same user. Check the UID and GID in `cpu.env`. |

For local diagnosis use `docker compose --env-file script-agent/cpu.env -f script-agent/compose.cpu.yaml logs --tail 60`. Redact private information before sharing logs.
