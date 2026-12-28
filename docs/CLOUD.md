# ChatGPT and speech APIs

This preview requires a **build from this checkout**. The v1.1.1 prebuilt image predates the new settings. Local processing is still the default. Turning on a cloud provider changes which data leaves the home.

| Profile | Conversation | Script tools | Primary speech | After a failed clarification |
| --- | --- | --- | --- | --- |
| Keep audio local | ChatGPT plan | Gemma | Local Wyoming stack | None |
| Cloud on a small host | ChatGPT plan | ChatGPT plan | DeepSeek ASR | OpenAI GPT-Transcribe |
| Reverse the speech providers | ChatGPT plan | ChatGPT plan | OpenAI GPT-Transcribe | DeepSeek ASR |
| Keep the local first pass | Any configured chat | Gemma or ChatGPT plan | Local Wyoming stack | Either speech API |

Each row is an example. Pick the providers independently. The [ChatGPT plan integration](https://developers.openai.com/siwc/token-sharing-open-source) is in preview. [Audio and transcription are separate](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations). Use a paid speech API key or keep speech local. Both API presets accept English and Italian audio.

## New installation on a small host

1. Follow the [deployment guide](DEPLOYMENT.md) and run `./hybrid setup`. Choose **Build from this checkout**, **Start a new installation with ChatGPT instead of Gemma** and **Skip speech installation**. This skips the local model downloads. The image build still compiles llama.cpp. Existing provider profiles take precedence over first-start choices.
2. Under **Optional speech API keys**, enter one or both credentials. Leave an existing key blank to retain it. Save and run `./hybrid up`. Use a Home Assistant TTS provider for spoken replies.
3. Open the dashboard using `http://127.0.0.1:15026/settings`. For a remote Docker host, first run `ssh -N -L 15026:127.0.0.1:15026 user@docker-host` on your computer. Adjust the ports if needed. The OAuth return address must use the numeric loopback address in the browser. Keep the dashboard private.
4. Choose **Continue with ChatGPT** and authorize plan usage. The installation uses one account registration. Anyone using the enabled profiles can consume that account's quota. **Refresh models** fetches choices for that account. Review [usage and credit limits](https://chatgpt.com/settings/usage).
5. Under **Provider profiles**, choose **Hybrid** or **API only**. Select **ChatGPT plan** independently for **Conversation** and **Script tool calling**. API-only mode requires remote providers for both roles. A separate conversation fallback is optional. Configure one only if you want to send requests to it when the first provider fails. New ChatGPT profiles select **GPT-6 Luna**. Choose another listed model if Luna is unavailable, or select **Automatic** to use the first visible model in the saved list.
6. For **Primary speech recognition** choose **DeepSeek ASR** or **OpenAI GPT-Transcribe**. You can select the other preset under **Speech after clarification**, or choose **none**. Save profiles. Check the key indicator for each API. Settings shows the active speech engines separately from the saved choices until the service restarts. **Test saved connection** sends synthetic silence, a short chat request or a single synthetic tool request. The tool check requires the expected empty-argument call and never executes it. These tests can incur charges and do not measure recognition quality.
7. Run `./hybrid up` to apply the saved profiles. Recreating the service clears chats and recordings in memory. Configure the [Home Assistant bridge](DEPLOYMENT.md) as the pipeline's STT and conversation agent. Start with a read-only question.

An explicit GPT-6 Luna selection uses low reasoning effort for ChatGPT plan requests from script tools, conversation and conversation fallback. Automatic and other ChatGPT model selections use the selected model's default reasoning effort. OpenAI API-key profiles continue to use their API defaults. The dashboard retains saved model selections when the model list is refreshed, including **Automatic** and unavailable models.

## Existing installations

Back up settings before updating. Select the local build in setup and keep the existing speech installation for local recognition. In Settings, change only the roles you want to move. A mixed installation needs **Hybrid** mode. To avoid running the separate Whisper and Piper containers when switching to API speech, stop those services and choose **Skip speech installation** in setup. Confirm that your pipeline has another TTS provider first.

To return to local speech, select managed or external voice services, enable a language and choose **Switch to local Wyoming recognition**. This one-time request removes any speech API fallback and changes API-only mode to Hybrid. It preserves chat and tool choices. **Keep saved recognition engine and fallback** leaves API speech enabled if configured. Check both speech roles in Settings after startup.

Before returning to the v1.1.1 image, switch away from ChatGPT profiles and remove dedicated speech keys from the mounted credentials file. For each official speech API you keep, configure an endpoint-matched role key (`stt_primary` or `stt_fallback`) first. Otherwise, disable the API or switch to Wyoming before downgrading. The launcher checks compatibility in a separate container before replacing the service. If it stops, keep **Build from this checkout** while adjusting the configuration.

In Standard mode, **My home** resolves direct device commands locally. With script routing, the tool provider can propose calls for local validation. ChatGPT receives the text, relevant history, instructions and tool definitions for requests routed to it. Alias configuration can include catalog search results. The optional DeepSeek home summaries setting remains specific to DeepSeek.

## ChatGPT home catalog

Select **ChatGPT plan** under **Script tool calling** to review the **ChatGPT home catalog** policy. New ChatGPT tool profiles start with **Hybrid improved**, including when you start a new installation with ChatGPT in setup. Existing profiles keep their saved policy. Older profiles without a saved policy use **Standard**. Choose **Standard** to disable sharing through this planner, then save and restart to apply the policy. Saving a different tool provider clears the ChatGPT policy.

| Policy | When the catalog is shared |
| --- | --- |
| Standard | Never through this planner. The existing routing and tool definitions still apply. |
| Hybrid improved (default for new profiles) | When the usual routing cannot resolve an eligible home request. |
| Always use catalog for eligible home requests | Before resolving eligible home requests, even if a local rule could handle them. This uses more of the signed-in plan. |

When a policy consults ChatGPT with the catalog, it sends the current text, relevant administrator guidance, summaries of validated commands and outcomes in the same conversation, and the supported action catalog. Every eligible entry can be included, even if its name was absent from the request. Entries include spoken names, aliases, rooms, allowed operations, supported settings and temporary identifiers. Matching lights, heating controls and fans may include a limited state hint. Device names and aliases can identify people. Review what the catalog contains before using a sharing policy. The planner excludes raw previous transcripts, unrelated conversations, shopping items, recordings and Home Assistant entity IDs. Speech recognition has its own data settings.

The direct profile uses selected or discovered lights, heating controls, temperature and humidity sensors, and configured named scripts. Script routing uses its verified adapters for lighting, room heating, sensors and the timed fan. The catalog also supports active-device lists. The planner cannot call arbitrary Home Assistant services or add new permissions. Shopping, clock and calendar questions, alias setup, whole-home selectors and protected clarification flows retain their own routes. Optional free-form Studio shade interpretation stays on its existing path.

Try a preview such as “Could you turn off the study light and read the office temperature?” or “Mi spegni la luce dello studio e mi dici la temperatura in cucina?” Adjust the names to your home. A proposal can include up to eight distinct entries with one optional read at the end. Hybrid checks the requested names, order, values and permissions locally. An incomplete, conflicting or unsupported proposal stops before dispatch. A failure during dispatch can still leave earlier actions applied. Select **Standard** and restart to restore the previous routing.

### How Hybrid checks a catalog proposal

The local validator separates a recognized introduction or explanation from the request before matching the proposed actions. For example, “I'm working in the study. Could you turn the light on in there?” can use the room named in the first sentence. In “In bagno spegni il riscaldamento, poi la luce”, the second instruction can inherit the first verb within the same room. It cannot inherit a temperature, a color or a brightness setting.

These rules apply within one utterance. A sensor question can supply context for a read only. Hybrid still checks the device, operation, parameters, scope and order against the original catalog. Unclear references, quoted instructions, future conditions and unrecognized phrasing can require a clarification. For best results, name the room and device explicitly when switching between them.

## Clarification and recovery

In automatic and manual **My home** profiles, the second recognizer can review a single light or heating on/off request after a failed room clarification. For example, “Turn off the light” followed by “Office” works locally when the primary recognizer captures the room correctly. If it hears “Ofice”, both recordings may be transcribed again. This requires the same conversation, input device, language, catalog revision and execution mode within 60 seconds. A partial name only restricts the allowed target. An exact, compatible name is required before dispatch. Multiple actions, value changes, cancellations and incompatible rooms stay out of this retry path. Script routing has separate checks for commands and values.

If consent is reduced, select **Enable ChatGPT plan usage** to authorize again. A revoked or expired session requires a fresh sign-in. A plan usage limit pauses plan requests until you review **Manage usage** and choose **Resume plan usage**. A refusal ends that request without sharing the conversation with another provider. Signing out discards late results, including tool calls. Requests already sent may have reached the service.

## Data and credentials

- A primary speech API receives every spoken request through the bridge. The second speech service can receive both recordings when a clarification remains unresolved. It does not automatically retry every outage. Voice trials require local primary STT.
- The installer stores `stt_openai` and `stt_deepseek` in the private mounted credentials file. Switching presets changes which key is used. Each key is bound to the corresponding speech protocol and official endpoint. A matching advanced role credential takes priority. If an official endpoint has no matching key, the service blocks uploads and connection tests to it. An unconfigured speech fallback stays inactive. Custom endpoints that require authentication need their own role key. See [OpenAI transcription](https://developers.openai.com/api/docs/guides/speech-to-text) and [DeepSeek ASR](https://api-docs.deepseek.com/guides/asr/).
- OAuth credentials stay in the private data volume in `chatgpt-session.json`. Run one instance per volume. Settings backups exclude these credentials and the mounted secrets. Sign in again after restoring onto a new host. **Sign out** clears the local tokens and attempts remote revocation. Check ChatGPT settings if revocation could not be confirmed.
