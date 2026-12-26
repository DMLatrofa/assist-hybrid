"""Paired STT and conversation entities for a separate Assist pipeline."""
from homeassistant.const import Platform

from .alias_grant import async_register_alias_grants

PLATFORMS = [Platform.STT, Platform.CONVERSATION]


async def async_setup_entry(hass, entry):
    async_register_alias_grants(hass)
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def async_unload_entry(hass, entry):
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
