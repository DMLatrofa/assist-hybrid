# Assist Hybrid 1.1.1

A local-first Home Assistant conversation agent for Linux x86-64. The dashboard and guides are in English. English and Italian speech use the same Parakeet, Vosk and Wyoming pipeline.

- Check newly generated speech introductions against four synthetic samples per language on first managed startup. This adds setup time only. Existing prompts are reused. The earlier 1.1.0 tag did not pass the speech check and has no distribution image.
- Try a simulated home without connecting real devices.
- Run `./hybrid setup` to configure the Home Assistant connection, speech services, credentials and CPU limits in your browser.
- Discover supported entities exposed to Assist and inherit Home Assistant names and aliases. Set exceptions under **My home** and preview the result.
- Keep private entity and script IDs outside the image using optional [script bindings](https://github.com/DMLatrofa/assist-hybrid/blob/v1.1.1/docs/DEPLOYMENT.md).
- Keep existing manual selections and script routes. The background sync checks for changes every 90 seconds.
- Use four Parakeet CPU threads, shorter replies for simple requests and a confirmation question for specific Italian heating transcription errors. Compound actions retain their summaries.
- Use direct controls for lights and heating, read sensors, manage a shopping list and run selected Home Assistant scripts.
- Choose Docker-managed Piper and Whisper, existing Wyoming services or a text-only installation.

### Upgrading from 1.0.0

Back up your data using `./hybrid backup` before updating the checkout. Run `./hybrid setup`, check the image and speech settings and run `./hybrid up`. Existing manual profiles retain their selection. Test automatic discovery on a fresh volume if you want to compare it with your current profile. Review Assist exposure first. Newly exposed supported devices and scripts may become available at the next sync.

[Quick start](https://github.com/DMLatrofa/assist-hybrid/tree/v1.1.1#readme) · [Home profile](https://github.com/DMLatrofa/assist-hybrid/blob/v1.1.1/docs/HOME.md) · [Deployment](https://github.com/DMLatrofa/assist-hybrid/blob/v1.1.1/docs/DEPLOYMENT.md)

The attached container archive and the GHCR version tag contain the same CPU build. Verify the archive and load it with the following commands.

```sh
sha256sum -c SHA256SUMS
docker load -i assist-hybrid-linux-amd64.tar.gz
```

The optional bridge still needs installation in Home Assistant. Models download separately. The simulated home does not include physical devices or an Alexa gateway. Keep the dashboard and Wyoming services private.

Licensed under Apache-2.0. See the repository NOTICE for attribution.
