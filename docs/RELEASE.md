# Assist Hybrid 1.0.0

A local-first Home Assistant conversation agent for Linux x86-64. The dashboard and guides are in English. English and Italian speech use the same Parakeet, Vosk and Wyoming pipeline.

- Try a simulated home without connecting real devices.
- Run `./hybrid setup` to configure the Home Assistant connection, speech services, credentials and CPU limits in your browser.
- Select devices under **My home**, set room names and start temperatures, and preview calls before saving.
- Use direct controls for lights and heating, read sensors, manage a shopping list and run selected Home Assistant scripts.
- Choose Docker-managed Piper and Whisper, existing Wyoming services or a text-only installation.

[Quick start](https://github.com/DMLatrofa/assist-hybrid/tree/v1.0.0#readme) · [Home profile](https://github.com/DMLatrofa/assist-hybrid/blob/v1.0.0/docs/HOME.md) · [Deployment](https://github.com/DMLatrofa/assist-hybrid/blob/v1.0.0/docs/DEPLOYMENT.md)

The attached container archive and the GHCR version tag contain the same CPU build. Verify the archive and load it with the following commands.

```sh
sha256sum -c SHA256SUMS
docker load -i assist-hybrid-linux-amd64.tar.gz
```

The optional bridge still needs installation in Home Assistant. Models download separately. The simulated home does not include physical devices or an Alexa gateway. Keep the dashboard and Wyoming services private.

Licensed under Apache-2.0. See the repository NOTICE for attribution.
