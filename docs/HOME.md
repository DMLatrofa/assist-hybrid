# Discover a home from Home Assistant

## Automatic setup

1. Review **Assist exposure** in Home Assistant, including the actions of any exposed scripts. Give each device a clear name and assign rooms there. A newly exposed supported entity can become controllable on the next sync. Scripts can affect other devices. Expose only scripts that are safe to run by name without arguments.
2. Enable **Assist discovery** during setup. Choose the v1.2.0 image or build locally. For a manually maintained CPU deployment use `HYBRID_DISCOVERY=true` with `HYBRID_START_RESTRICTED=false`. A mounted deployment without the environment variable can use an empty file named `assist-discovery.enabled` beside `providers.json`. An explicit environment value takes precedence.
3. Open **My home**. Names, room shortcuts, groups and supported device types are derived from Home Assistant. Try “Turn off the office light” or “Spegni studio” in **Preview**. Preview reads the live catalog and can read state. It never sends a device action.
4. Save an exception only when needed. Add a nickname, pick a main light for a room, or exclude a device from direct commands. **Use Home Assistant defaults** removes that exception. A custom name never grants exposure. Use **Exceptions only** to review saved changes.

The background check runs every 90 seconds. Direct commands check the live Assist catalog again before dispatch. During a change, wait for the next sync and refresh the page. A changed device, area or group can invalidate an exception. Review it before resetting. If multiple lamps match, use a unique name or select the main lamp. An exposed group takes precedence over its members. Overlapping groups can block a bulk command. Keep relays and individual group members out of Assist when they should never be addressed separately.

Automatic direct controls cover lights, heating, temperature and humidity sensors, one shopping list and named scripts. A plain temperature adjustment omits the heating mode. Device behavior depends on its integration. For timed actions, schedules or special startup temperatures, keep those rules in Home Assistant. Hybrid does not infer automation semantics from an entity name.

### Existing installations

A saved `home-profile.json` keeps its previous selection and mode. An existing installation with script routing overrides keeps the script planner, parameter checks and conversational aliases. Its **My home** link opens the exceptions in **Aliases and verification**. Newly discovered names can reuse only supported script targets. Existing scripts keep their configured permissions, including explicit local grants. Removing an exposed device is separate from changing what a script does internally. Review script permissions and parameters in Home Assistant.

A direct installation persists only local exceptions in `assist-exceptions.json`. A script installation uses the existing overrides and a small `assist-script-routing.json` marker so a temporary loss of scripts cannot silently enable direct control. Back up these files before changing mode. Try a new mode on a separate volume. Compare targets, parameters, denials, follow-ups and voice latency before moving a live installation.

To try discovery without a real home, start a separate local demo with a fresh volume and unused ports.

```sh
HYBRID_DISCOVERY=true DEMO_WEB_PORT=15016 DEMO_VOICE_PORT=10516 docker compose -p hybrid-discovery -f compose.demo.yaml up -d --build --wait
docker compose -p hybrid-discovery -f compose.demo.yaml exec -T demo cat /data/admin-token
```

Open [the discovery demo](http://127.0.0.1:15016/house) with any username and the printed local password. Try “Accendi cucina” and add “kitchen” as an exception. Stop it with `docker compose -p hybrid-discovery -f compose.demo.yaml down`. The standard demo and smoke test use the original script fixture.

## Manual selection

Open **My home**. Home Assistant controls what is exposed to Assist. This page limits the assistant to a smaller selection. The dashboard reads current exposure again when you preview, save or issue a command. An exposed device remains outside this profile until you select and save it.

### First five minutes

1. In Home Assistant expose the entities you intend to use to Assist. Open **My home** or reload it after changing exposure. Use the room search or type filter.
2. Select a light. Enter the names **office, studio**. Select a second light only if you want to control it separately, using a distinct name such as **desk lamp, scrivania**.
3. For an exposed climate entity, enter **office, studio** again. The word “radiator” or “termosifone” selects heating. A short “turn on office” selects the light.
4. Choose a heating start temperature or leave it empty to keep the current setpoint. For example, choose 25 °C as the default and 21 °C for one specific room. A spoken target overrides both. Repeating “turn on” while heating is already enabled keeps the current target.
5. Under **Try a command**, choose a language and click **Preview**. Check the target IDs, service names and parameters. The preview can read live state and shopping list entries. It never writes to the home.
6. Enable **Use this profile for commands**, click **Review and save** and check the selection. The change applies immediately. An empty active profile blocks all device commands. When the switch is off, script routing applies and the selection on this page is inactive.

In the simulated home, select **Luce cucina**, **Office radiator** and **Office temperature**. Use **kitchen, cucina** for the bulb and **office, studio** for the other two. Try the examples below. The simulation rejects actual service calls.

| English | Italian |
| --- | --- |
| Turn on the kitchen light | Accendi cucina |
| Set the kitchen light to 20% | Luce cucina al 20% |
| Light kitchen magenta at 20% | Luce cucina magenta al 20% |
| Turn on heating in the office | Accendi il termosifone dello studio |
| Set the office to 22 degrees | Metti lo studio a 22 gradi |
| Turn off kitchen and turn on heating in the office | Spegni cucina e accendi il riscaldamento in studio |
| What is the temperature in the office? | Quanti gradi ci sono in studio? |

## Supported selections

- **Lights** support on/off. Brightness from 1 to 100 percent, common colors and warm or cool white depend on the reported color modes. A light group is a single selection affecting its members. Review the membership before saving. Choose the group or its individual members. A changed group must be removed and reviewed before reuse.
- **Heating** uses Celsius climate entities with heat and off modes. Select devices intended for direct control. A climate entity with a schedule or separate room controller may override a direct change. Setpoints are limited to 5–35 °C and the reported device range. When a thermostat is in another mode the assistant asks for clarification.
- **Temperature and humidity** use read-only sensors with the corresponding device class. Give each a room name. Try “What is the humidity in the office?”.
- **Shopping** supports one to-do list. Try “Read the shopping list”, “Add milk to the shopping list” or “Complete milk on the shopping list”. Completion requires one exact match.
- **Special automations** use an exposed script that works without input parameters. For example, create a 15-minute fan timer in Home Assistant and name its script **bathroom fan, ventola bagno**. Say “Run bathroom fan” or “Avvia ventola bagno”. Check the entire script before granting access. Home Assistant executes its contents, including actions on devices outside this selection.

The profile resolves device commands locally with a fixed grammar. A configured chat provider can still answer general questions. The **Scripts**, **Names** and conversational alias tools configure the separate script routing mode. Use **My home** to edit the active profile's spoken names. An administrator can switch modes, so keep the dashboard private.

## Scope of a command

A connected voice command takes effect immediately. Multiple actions are checked together and sent sequentially. An error stops the remaining calls. Earlier accepted actions cannot be rolled back automatically. “Accepted” reports the Home Assistant acknowledgement, which can precede a physical change.

“Turn off everything” covers selected lights and heating only. A missing target, changed exposure or unavailable selected device blocks the affected plan. “Which lights are on?” can open one follow-up turn to turn off just the listed lights. Use the same conversation and device within 60 seconds. A new light switched on after the answer stays outside that list.

The profile is stored in the private data volume as `home-profile.json`. Back it up with `./hybrid backup`. Recheck device assignments when moving a backup to a different home.
