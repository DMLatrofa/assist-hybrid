# Assist Hybrid

## 1.2.1

- Compare all three speech engines on fixed, checksum-verified synthetic samples in English and Italian. Test fresh Piper synthesis and the live Wyoming connection separately.

## 1.2.0 (source only)

- Choose local Gemma or an optional ChatGPT plan for script tool calling. Configure conversation separately. New ChatGPT profiles use GPT-6 Luna with low reasoning effort.
- Validate English and Italian home requests locally when ChatGPT proposes actions from the allowed device catalog.
- Configure DeepSeek or OpenAI for primary speech recognition or a second pass after a failed clarification. Local speech is still available.
- Support a single on/off verb for a light and heating in the same room. Check both targets before dispatch.
- Use the published image for cloud settings and check provider compatibility before switching images.

## 1.1.1

- Validate newly generated managed Piper introductions against four local synthetic utterances per language before saving. Keep installed introductions and external Piper setups unchanged.

## 1.1.0 (unreleased)

- Discover supported Assist entities, rooms and aliases at startup and refresh the catalog in the background. Keep existing manual profiles and script routing.
- Load and back up private bindings for the reference script adapter without rebuilding.
- Configure exceptions under My home. The prebuilt image supports discovery and source builds remain available.
- Use four CPU threads for the two Parakeet passes. Give a brief acknowledgment for simple light commands and keep detailed results for multiple actions.
- Ask for confirmation of a narrowly misheard Italian radiator request. Validate the same target again before sending a command.

## 1.0.0

- Configure direct controls, scripts, aliases and heating defaults under My home.
- Preview a draft against a simulated home or your own exposed catalog.
- Support one-turn inventory follow-ups and multi-room heating in English and Italian.
- Add a browser installer, optional Compose speech services and a CPU image release.

First standalone CPU distribution. The internal Script Agent identifier remains compatible with existing Wyoming clients.
