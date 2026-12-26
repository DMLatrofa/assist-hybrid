# Optional Echo integration

The reference installation uses a private custom Alexa skill in development mode. Its Italian invocation name is **Casa Jarvis**. A request can include the skill and the command in one utterance. The intent carries the command text to Hybrid, so adding a supported room alias does not require another Alexa routine.

## Request path

1. An Echo sends speech to Amazon. Alexa must first route the request to the skill.
2. A separate HTTPS gateway receives the skill request on port 443. The reference deployment uses Tailscale Funnel on a dedicated node.
3. The gateway checks Amazon's signature and timestamp, the application ID and the linked Alexa user. It rejects duplicate requests, unexpected locales and administrative operations.
4. The gateway forwards a transcript over a private connection, using a distinct conversation ID for each Alexa session. Hybrid resolves the command against the same local scripts and aliases used by Assist.
5. The gateway returns plain speech through the skill response. It keeps the session open only when a follow-up is needed.

## Reproducing the design

This repository ships the assistant and the Home Assistant bridge. You supply the skill and HTTPS gateway. Create an interaction model for your locale with a command intent, sample phrases and a slot for the requested action. Test the invocation in the developer simulator first. For an English skill, an example request is “Alexa, ask Casa Jarvis what time it is.” The reference installation uses the Italian locale.

Keep the gateway separate from the administration interface. Only the skill endpoint should be public. Keep Wyoming, Home Assistant and the dashboard private. Use an Alexa SDK verifier and an explicit account allowlist. Anyone within speaking distance of an authorized Echo may be able to issue commands.

Start with a time query. Verify a single signed request, one spoken answer and no device changes. Then test a harmless read on the physical Echo. Only enable individual action types after checking their target and permissions. A simulator result alone cannot confirm how the microphone or Amazon's routing will behave.

## Limits observed in daily use

The shorter wake phrase with just “Jarvis” sometimes went to Alexa's built-in device search. The skill cannot handle a request that Amazon never sends it. The reference setup therefore keeps the two-word invocation. Reading Echo history in Home Assistant is useful for troubleshooting, but replaying those entries as commands can cause duplicate replies or actions.

Alexa processes speech through Amazon even if Hybrid uses only local models. The skill receives text, so the two-recording audio fallback available through the Home Assistant bridge is unavailable on this path.
