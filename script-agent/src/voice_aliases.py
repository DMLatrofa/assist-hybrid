"""Local, add-only alias proposals. No generic model or executable tool is involved."""
import asyncio
import copy
from dataclasses import dataclass
import re

import alias_admin as aa
from action_validation import (_requested_domains, catalog_aliases, single_light_area,
                               uncertain_command, words)
from alias_language import parse_alias_request, safe_alias
from room_lights import reserved_shortcut_area


class Refused(ValueError):
    """A fixed, safe explanation for Assist."""


class UnknownDestination(Refused):
    """A name absent from both active scripts and the full catalog."""


@dataclass(frozen=True)
class AliasTurn:
    grant: str
    device_id: str = ""
    satellite_id: str = ""

    async def verify(self, state, conversation_id, turn_id, text, confirm_turn):
        if (not isinstance(self.grant, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{43}", self.grant)
                or not conversation_id or not turn_id
                or not all(isinstance(item, str) for item in
                           (self.device_id, self.satellite_id, conversation_id, turn_id))):
            return False
        try:
            return await asyncio.wait_for(state.hass.claim_alias_turn(
                self.grant, conversation_id, turn_id, self.device_id, self.satellite_id, text,
                confirm_turn
            ), timeout=5) is True
        except Exception:
            # Old bridge, disconnected HA, malformed reply or expired grant.
            return False


@dataclass(frozen=True)
class PendingDestination:
    alias: str
    scope: tuple
    expires: float
    turn_id: str | None

    def question(self):
        return f"Qual è il nome esatto del dispositivo o della stanza per «{self.alias}»?"


@dataclass(frozen=True)
class PendingAlias:
    alias: str
    destination: str
    proposal: dict
    scope: tuple
    expires: float
    turn_id: str | None

    def question(self):
        change = self.proposal["changes"][0]
        if change["kind"] == aa.ENTITY and change["members"]:
            label = f"al gruppo «{self.destination}» con {len(change['members'])} membri"
        elif change["kind"] == aa.AREA:
            label = f"alla stanza «{self.destination}»"
        elif change["kind"] == aa.FLOOR:
            label = f"al piano «{self.destination}»"
        else:
            label = f"a «{self.destination}»"
        return f"Vuoi aggiungere il nome «{self.alias}» {label}?"


def _spellings(label):
    literal = tuple(words(label))
    yield literal
    if literal and literal[0] in ("il", "la", "lo", "le", "l"):
        yield literal[1:]


def _active_targets(tools, labels, *, unscoped=None):
    """A catalog entry alone never authorizes a voice edit."""
    keys = set()
    for tool in tools:
        for field, mapping in tool.name_map.items():
            kind = tool.field_kinds.get(field)
            if kind not in (aa.ENTITY, aa.AREA, aa.FLOOR):
                continue
            for name, ids in mapping.items():
                if tuple(words(name)) in labels:
                    scoped = unscoped.field_names(tool.name, field) if unscoped else {}
                    keys.update((kind, target) for target in ids
                                if target not in scoped and target in tool.field_targets.get(field, ()))
    return keys


def _resolve(state, label, aliases):
    labels = set(_spellings(label))
    ids = set().union(*(aliases.get(key, ()) for key in labels))
    permitted = _active_targets(state.tools.values(), labels)
    if not permitted:
        if not ids:
            raise UnknownDestination()
        raise Refused("La destinazione non è disponibile per Assist.")
    if len(permitted) != 1 or len(ids) != 1:
        # Ignore an optional article only when it introduces no competing target.
        literal = next((key for key in _spellings(label) if aliases.get(key) == ids), ())
        area = single_light_area(state, literal, ids)
        if area is None or permitted != {(aa.AREA, area)}:
            raise Refused("Quel nome indica più destinazioni. Ripeti la richiesta con un nome univoco.")
        labels = {literal}
    kind, target = next(iter(permitted))
    if target not in ids or (kind == aa.ENTITY and target not in state.hass_info.entities):
        raise Refused("La destinazione non è disponibile per Assist.")
    if (kind, target) not in _active_targets(state.tools.values(), labels,
                                             unscoped=state.overrides.names):
        raise Refused("Questa destinazione ha nomi specifici per lo script. Usa il pannello alias.")
    return kind, target


def _base_label(tokens):
    if tokens and tokens[0] in ("il", "la", "lo", "le", "l"):
        tokens = tokens[1:]
    if tokens and tokens[0] in ("luce", "luci", "lampada", "lampade"):
        tokens = tokens[1:]
        if tokens and tokens[0] in ("di", "in", "del", "della", "dello"):
            tokens = tokens[1:]
    return tokens


def _check_name(state, aliases, alias, kind, target):
    if reserved_shortcut_area(state, alias):
        raise Refused("Questo nome è già usato per una luce o una stanza.")
    domains = _requested_domains(words(alias))
    if uncertain_command(alias) or (kind == aa.ENTITY and domains - {target.split(".")[0]}):
        raise Refused("Scegli un nome che descriva la destinazione senza comandi.")
    for tokens in _spellings(alias):
        if not tokens:
            raise Refused("Scegli un nome più preciso.")
        owners = aliases.get(tokens, set())
        if owners == {target}:
            raise Refused("Questo nome è già associato alla stessa destinazione.")
        if owners:
            raise Refused("Questo nome è già in uso. Scegli un nome diverso.")
        # A longer name must not take over a device + room command.
        for i, word in enumerate(tokens):
            if (word in {"in", "nel", "nello", "nella", "di", "del", "dello", "della"}
                    and aliases.get(tokens[:i]) and aliases.get(tokens[i + 1:])):
                raise Refused("Questo nome può confondersi con un altro comando. Scegli un nome diverso.")
    # Check both directions, including "la luce in studio" vs "studio".
    base = _base_label(tuple(words(alias)))
    if not base or any(_base_label(other) == base for other in aliases):
        raise Refused("Questo nome può confondersi con un altro comando. Scegli un nome diverso.")


def propose(state, text, scope, expires, turn_id):
    try:
        result = parse_alias_request(text, allow_missing_destination=True)
    except ValueError as exc:
        raise Refused(str(exc)) from None
    if not result:
        raise Refused("Ripeti il nome nuovo e quello attuale.")
    return _propose_names(state, *result, scope, expires, turn_id)


def clarify_destination(state, previous, destination, expires, turn_id):
    if destination:
        destination = destination.strip(" ")
        if destination.endswith((".", "!")):
            destination = destination[:-1].rstrip(" ")
        if not safe_alias(destination):
            raise Refused("Usa il nome esatto della destinazione senza comandi.")
        destination = " ".join(destination.split())
    return _propose_names(state, previous.alias, destination, previous.scope, expires, turn_id,
                          clarification_expires=previous.expires)


def _propose_names(state, alias, destination, scope, expires, turn_id, *, clarification_expires=None):
    if not getattr(state, "overrides_path", None):
        raise Refused("Il salvataggio degli alias non è configurato.")
    if not state.reload_lock.acquire(blocking=False):
        raise Refused("Configurazione occupata. Riprova tra poco.")
    try:
        aliases = catalog_aliases(state)
        try:
            if not destination:
                raise UnknownDestination()
            kind, target = _resolve(state, destination, aliases)
        except UnknownDestination:
            literal = tuple(words(alias))
            area = single_light_area(state, literal, aliases.get(literal, set()))
            if area is not None and (aa.AREA, area) in _active_targets(state.tools.values(), {literal}):
                raise Refused(f"«{alias}» è già disponibile. Puoi dire «Accendi {alias}».") from None
            _check_name(state, aliases, alias, None, None)
            return PendingDestination(alias, scope, expires if clarification_expires is None
                                      else clarification_expires, turn_id)
        _check_name(state, aliases, alias, kind, target)
        proposal = aa.make_proposal(state, [{"kind": kind, "id": target, "names": [alias]}],
                                    local_add=True)
        change = proposal["changes"][0]
        if change["collisions"] or alias not in change["after"]:
            raise Refused("Questo nome è già in uso.")
        return PendingAlias(alias, destination, proposal, scope, expires, turn_id)
    finally:
        state.reload_lock.release()


def save(state, request):
    """Run on a worker, never on HA's event loop or the model worker."""
    if not state.reload_lock.acquire(blocking=False):
        raise Refused("Configurazione occupata. Ripeti la richiesta.")
    try:
        if not state.overrides_path or not aa.current_proposal(state, request.proposal):
            raise Refused("La configurazione è cambiata. Ripeti la richiesta.")
        change = request.proposal["changes"][0]
        kind, target = change["kind"], change["id"]
        aliases = catalog_aliases(state)
        if _resolve(state, request.destination, aliases) != (kind, target):
            raise Refused("La destinazione è cambiata. Ripeti la richiesta.")
        _check_name(state, aliases, request.alias, kind, target)
        candidate = copy.deepcopy(state.overrides)
        aa.set_local(candidate, kind, target, change["after"])
        rebuilt = aa.rebuild_tools(state.hass_info, state.all_tools, candidate.names)
        available = candidate.scripts.select(rebuilt)
        if _active_targets(available, {tuple(words(request.alias))}) != {(kind, target)}:
            raise Refused("Non posso usare questo nome per una sola destinazione.")
        aa.apply_candidate(state, state.hass_info, rebuilt, candidate, prune=False)
    finally:
        state.reload_lock.release()
