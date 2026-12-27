"""Bounded, unauthenticated public GitHub lookups. No links from documents are followed."""

import asyncio
from dataclasses import dataclass
import json
import re

import httpx

from .baidu import normalize

API = "https://api.github.com"
REPO = re.compile(r"[\w-]{1,39}/[\w.-]{1,100}", re.ASCII)
SIGNAL = re.compile(r"plug-?in|extension|\.mcpb|插件|扩展|\.tgz|\.tar\.gz|MCP|SKILL\.md|技能", re.I)


@dataclass(frozen=True)
class Source:
    repo: str
    license: str
    path: str
    lines: tuple[str, ...]
    references: tuple[str, ...] = ()

    @property
    def url(self):
        return f"https://github.com/{self.repo}/blob/HEAD/{self.path}"


async def fetch(client, url, params=None):
    try:
        async with client.stream("GET", url, params=params) as resp:
            if resp.status_code != 200:
                return None
            data = bytearray()
            async for block in resp.aiter_bytes(chunk_size=32768):
                data.extend(block)
                if len(data) > 512 * 1024:
                    return None
            return data.decode("utf8", errors="replace")
    except httpx.HTTPError:
        return None


async def metadata(client, project, *, term="", hint=""):
    if hint:
        if not REPO.fullmatch(hint) or ".." in hint:
            return []
        body = await fetch(client, f"{API}/repos/{hint}")
    else:
        q = f"{project} {term} in:name,description,readme" if term else f"{project} in:name"
        body = await fetch(client, f"{API}/search/repositories", {"q": q, "per_page": 18})
    if not body:
        return []
    try:
        obj = json.loads(body)
        items = [obj] if hint else obj["items"]
    except (ValueError, KeyError, TypeError):
        return []
    result = []
    if not isinstance(items, list):
        return []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("license"), dict):
            continue
        name = item.get("full_name")
        license_id = item["license"].get("spdx_id")
        if not isinstance(name, str) or not isinstance(license_id, str):
            continue
        if (
            REPO.fullmatch(name)
            and ".." not in name
            and not item.get("private")
            and normalize(project) in normalize(name.split("/")[1])
            and license_id
            and license_id != "NOASSERTION"
        ):
            result.append((name, license_id))
    return result


def excerpt(body):
    lines = []
    for raw in body.splitlines():
        # Keep labels but strip link targets, embedded images and HTML attributes.
        line = re.sub(r"\]\([^)]*\)|<[^>]*>", " ", raw)
        line = " ".join(re.sub(r"[\[\]*|]", " ", line).split())[:240]
        if SIGNAL.search(line) and line not in lines and len(line) >= 8:
            lines.append(line)

    def priority(line):
        if re.search(r"plugin.*\.tar\.gz|\.tgz|community.catalog plugin|原生插件|type local", line, re.I):
            return 0
        return 1 if re.search(r"plug-?in|插件|extension", line, re.I) else 2

    return tuple(sorted(lines, key=priority)[:9])


async def document(client, name, license_id):
    base = f"https://raw.githubusercontent.com/{name}/HEAD/"
    path = "README.md"
    body = await fetch(client, base + path)
    if not body:
        return None
    lines = excerpt(body)
    linked = re.findall(r"https://github\.com/([\w-]+/[\w.-]+)", body, re.ASCII)
    if "docs/plugins.md" in body:
        detailed = await fetch(client, base + "docs/plugins.md")
        if detailed and (snippets := excerpt(detailed)):
            path, lines = "docs/plugins.md", snippets
    return Source(name, license_id, path, lines, tuple(s.lower() for s in linked)) if lines else None


async def evidence(client, request, primary, term, hints):
    other, *named = await asyncio.gather(
        metadata(client, request.project, term=term),
        *(metadata(client, request.project, hint=name) for name in hints),
    )
    candidates = {}
    # Keep a mix of the original name match, the cloud's keyword and exact Baidu leads.
    for batch in [*named, primary[:7], other, primary[7:]]:
        for name, license_id in batch:
            candidates.setdefault(name.lower(), (name, license_id))
    docs = await asyncio.gather(*(document(client, *item) for item in list(candidates.values())[:14]))
    return [doc for doc in docs if doc][:10]
