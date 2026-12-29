# Assist Hybrid 1.2.1

Choose local Gemma or sign in with ChatGPT for Home Assistant commands. You can choose a different provider for general conversation and keep voice recognition local. The dashboard and guides are in English. Voice commands work in English and Italian.

## What changed

This is the first 1.2 release with a prebuilt image. The v1.2.0 tag stopped during speech verification. The release check now compares all three engines on the same synthetic recordings across runs. Fresh Piper speech is tested separately and transcription can still vary.

- **ChatGPT is optional.** Choose **Continue with ChatGPT** in Settings. New ChatGPT profiles use GPT-6 Luna with low reasoning effort. You can change the model or return to Gemma.
- **Hybrid improved** tries the usual routing first. For eligible unresolved requests, it can send ChatGPT the text, relevant context and permitted home catalog, including names, aliases, available actions and some states. Hybrid checks proposed actions locally. Choose **Standard** to disable this catalog planner.
- **Speech recognition is independent.** Keep Parakeet, Vosk and Wyoming, or configure DeepSeek ASR and OpenAI GPT-Transcribe with separate API keys. A primary speech API receives each recording. A speech fallback can receive both recordings after an unsuccessful clarification. Signing in with ChatGPT does not provide speech API credit.
- **One verb can control two devices.** Try “Turn on the light and heating in the study” or “Accendi luce e riscaldamento in studio”. Check both targets in the dashboard preview before using the command in your home.

## Install or upgrade

Use the [quick start](https://github.com/DMLatrofa/assist-hybrid/tree/v1.2.1#readme) to try a simulated home or follow the [deployment guide](https://github.com/DMLatrofa/assist-hybrid/blob/v1.2.1/docs/DEPLOYMENT.md). The prebuilt CPU image targets Linux x86-64 with UID and GID 1000. Setup supports a local build for other user IDs.

For an existing installation, run `./hybrid backup` before updating. Keep a separate private copy of your deployment files and credentials. Select the new image in `./hybrid setup`, retain the desired speech settings and run `./hybrid up`. Existing profiles retain their choices. Recreating the container clears active conversations and temporary debug recordings. Sign in again if restoring to a new volume.

[ChatGPT and speech configuration](https://github.com/DMLatrofa/assist-hybrid/blob/v1.2.1/docs/CLOUD.md) · [Home discovery and exceptions](https://github.com/DMLatrofa/assist-hybrid/blob/v1.2.1/docs/HOME.md)

Pull the image directly with `docker pull ghcr.io/dmlatrofa/assist-hybrid:v1.2.1`. To load it from the attached archive instead, download both assets and run these commands from the same directory.

```sh
sha256sum -c SHA256SUMS
docker load -i assist-hybrid-linux-amd64.tar.gz
```

Models download separately. Install the optional bridge in Home Assistant and keep dashboard and Wyoming ports private. The demo uses a simulated home and needs no personal credentials.

Released under Apache-2.0. See [NOTICE](https://github.com/DMLatrofa/assist-hybrid/blob/v1.2.1/NOTICE) for attribution.
