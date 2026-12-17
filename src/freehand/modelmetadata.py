"""Small, offline model capabilities shared by catalog sync and the connection editor."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any
import urllib.parse

LIMITS = ("context_window", "max_output_tokens")
# Freehand's reasoning effort levels, in order; "none" turns thinking off where a model allows that.
LEVELS = ("none", "low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORTS = ("low", "medium", "high", "xhigh", "max")      # what a model without published levels is offered
# A service decides which levels a model takes, so they are kept per service: by the host of its API address, or by
# the catalog's provider name where the catalog gives no address. Several names may serve one host, tried in order.
HOST_PROVIDERS = (("api.openai.com", "openai"), ("chatgpt.com", "openai"), ("api.anthropic.com", "anthropic"),
                  ("generativelanguage.googleapis.com", "google"), ("api.x.ai", "xai"), ("api.groq.com", "groq"),
                  ("api.mistral.ai", "mistral"), ("amazonaws.com", "amazon-bedrock"), ("openai.azure.com", "azure"),
                  ("services.ai.azure.com", "azure-cognitive-services"), ("services.ai.azure.com", "azure"),
                  ("aiplatform.googleapis.com", "google-vertex"),
                  ("aiplatform.googleapis.com", "google-vertex-anthropic"))


def clean(value: Any) -> dict[str, Any]:
    """Only public, well-formed capability fields may reach the connection editor."""
    if not isinstance(value, dict):
        return {}
    result = {k: value[k] for k in LIMITS if type(value.get(k)) is int and 0 < value[k] <= 100_000_000}
    modalities = value.get("input_modalities")
    if isinstance(modalities, list) and modalities and all(isinstance(m, str) and m for m in modalities):
        result["input_modalities"] = sorted(set(modalities))
    if type(value.get("reasoning")) is bool:
        result["reasoning"] = value["reasoning"]
    return result


def capabilities(info: dict[str, Any]) -> dict[str, Any]:
    limits = info.get("limit") if isinstance(info.get("limit"), dict) else {}
    modalities = info.get("modalities") if isinstance(info.get("modalities"), dict) else {}
    return clean({"context_window": limits.get("context"), "max_output_tokens": limits.get("output"),
                  "input_modalities": modalities.get("input"), "reasoning": info.get("reasoning")})


def build(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Keep exact IDs; add bare aliases only when they cannot shadow an exact ID.

    Different hosts publish different limits for the same ID. Use the smallest reported limit rather than let
    catalog iteration order pick a host's larger allowance. These remain editable suggestions, not service facts.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for provider in catalog.values():
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict):
            continue
        for name, info in models.items():
            if isinstance(name, str) and name and isinstance(info, dict):
                entry = capabilities(info)
                if entry:
                    groups.setdefault(name, []).append(entry)
    aliases: dict[str, list[dict[str, Any]]] = {}
    for name, entries in groups.items():
        bare = name.rsplit("/", 1)[-1]
        if bare and bare not in groups:
            aliases.setdefault(bare, []).extend(entries)
    result = {}
    for name, entries in sorted({**groups, **aliases}.items()):
        merged: dict[str, Any] = {}
        for key in LIMITS:
            values = [entry[key] for entry in entries if key in entry]
            if values:
                merged[key] = min(values)
        inputs = [set(entry["input_modalities"]) for entry in entries if "input_modalities" in entry]
        if inputs:
            merged["input_modalities"] = sorted(set.intersection(*inputs))
        reasoning = [entry["reasoning"] for entry in entries if "reasoning" in entry]
        if reasoning:
            merged["reasoning"] = all(reasoning)
        result[name] = clean(merged)
    return result


def effort_levels(options: Any) -> str | None:
    """A model's levels as one string ("low high max"); "" when its reasoning cannot be set, None when unknown.
    A model that can only turn thinking on or off gets "none high": off, and on at the default level."""
    if not isinstance(options, list):
        return None
    if not options:
        return ""
    levels: set[str] = set()
    toggle = known = False
    for option in options:
        if isinstance(option, dict) and option.get("type") == "effort" and isinstance(option.get("values"), list):
            known = True
            levels.update(v for v in option["values"] if v in LEVELS)
        elif isinstance(option, dict) and option.get("type") == "toggle":
            known = toggle = True
    if not known:                                    # a token budget only: Freehand has no setting for it
        return None
    if toggle:
        levels.add("none")
        if levels == {"none"}:
            levels.add("high")
    return " ".join(level for level in LEVELS if level in levels)


def clean_efforts(value: Any) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict):
        return {}
    return {service: {name: levels for name, levels in models.items()
                      if isinstance(name, str) and isinstance(levels, str)
                      and all(level in LEVELS for level in levels.split())}
            for service, models in value.items() if isinstance(service, str) and isinstance(models, dict)}


def build_efforts(catalog: dict[str, Any]) -> dict[str, dict[str, str]]:
    """{service: {model: levels}}, the service being an API host or, without an address, the provider's name."""
    result: dict[str, dict[str, str]] = {}
    for name, provider in sorted(catalog.items()):
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict):
            continue
        api = provider.get("api")
        host = urllib.parse.urlparse(api).hostname if isinstance(api, str) else None
        service = result.setdefault(host or str(name), {})
        for model, info in models.items():
            levels = effort_levels(info.get("reasoning_options")) if isinstance(info, dict) else None
            if isinstance(model, str) and levels is not None:
                if model in service:                 # two providers on one host: only the levels both accept
                    levels = " ".join(v for v in service[model].split() if v in levels.split())
                service[model] = levels
    return {service: models for service, models in result.items() if models}


def efforts(tables: list[dict[str, dict[str, str]]], api_base: Any, model: str) -> list[str] | None:
    """The levels the service at *api_base* publishes for *model*: [] when they cannot be set, None when unknown."""
    host = (urllib.parse.urlparse(str(api_base or "")).hostname or "").lower()
    if not host or not model:
        return None
    services = [name for suffix, name in HOST_PROVIDERS if host == suffix or host.endswith("." + suffix)] + [host]
    plain = model.split("@", 1)[0]
    untagged = plain.split(":", 1)[0]
    names = list(dict.fromkeys((model, plain, plain.rsplit("/", 1)[-1], plain + "@default",
                                untagged, untagged.rsplit("/", 1)[-1], untagged + "@default")))
    for table in tables:
        for service in services:
            found = table.get(service) or {}
            for name in names:
                if name in found:
                    return found[name].split()
    return None


@lru_cache(maxsize=1)
def bundled_efforts() -> dict[str, dict[str, str]]:
    try:
        data = json.loads(Path(__file__).with_name("model-metadata.json").read_text(encoding="utf-8"))
        return clean_efforts(data.get("efforts") if isinstance(data, dict) else None)
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def bundled() -> dict[str, dict[str, Any]]:
    # No refresh here: installing, building and using Freehand must not depend on the catalog service being up.
    try:
        data = json.loads(Path(__file__).with_name("model-metadata.json").read_text(encoding="utf-8"))
        models = data.get("models") if isinstance(data, dict) else None
        return {name: clean(info) for name, info in models.items()} if isinstance(models, dict) else {}
    except (OSError, ValueError):
        return {}


def lookup(model: str) -> dict[str, Any]:
    found = bundled().get(model)
    if found is None and ":" in model:
        found = bundled().get(model.split(":", 1)[0])
    return clean(found)
