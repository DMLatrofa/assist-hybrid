# Set up a home in the dashboard

Open **My home**. Home Assistant controls what is exposed to Assist. This page limits the assistant to a smaller selection. The dashboard reads current exposure again when you preview, save or issue a command. An exposed device remains outside this profile until you select and save it.

## First five minutes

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
