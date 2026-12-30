"""Who may see which files.

Rules live in data/access.toml, one table per source. A key is the start of a path inside the source,
a value is the groups that may see those files. The longest matching key wins; anything unmatched is
visible to "all". The file names private documents, so it stays with the data and out of git.

    [handbook]
    "finance/" = ["finance"]
    "finance/public/" = ["all"]
"""

import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from rag.registry import Registry

EVERYONE = "all"


@dataclass(frozen=True)
class Access:
    rules: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    def _match(self, doc_id: str) -> tuple[str, str] | None:
        source, _, path = doc_id.partition("/")
        matches = [prefix for prefix in self.rules.get(source, {}) if path.startswith(prefix)]
        return (source, max(matches, key=len)) if matches else None

    def groups_for(self, doc_id: str) -> list[str]:
        match = self._match(doc_id)
        return list(self.rules[match[0]][match[1]]) if match else [EVERYONE]

    def unused(self, doc_ids: Iterable[str]) -> list[str]:
        """Rules that match no document, usually a mistyped path that left files open to all."""
        used = {self._match(doc_id) for doc_id in doc_ids}
        return [f"{s}: {p}" for s, prefixes in self.rules.items() for p in prefixes if (s, p) not in used]


def load_access(path: Path) -> Access:
    if not path.exists():
        return Access()
    rules = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    for source, prefixes in rules.items():
        if not isinstance(prefixes, dict):
            raise ValueError(f"{path.name}: {source} must be a table of paths")
        for prefix, groups in prefixes.items():
            if not isinstance(groups, list) or not all(isinstance(g, str) and g for g in groups):
                raise ValueError(f"{path.name}: {source} {prefix!r} needs a list of group names")
    return Access(rules)


def rules_for(path: Path, registry: Registry) -> Access:
    """The rules, refusing to open restricted documents to all because the file has gone missing."""
    if not path.exists() and registry.has_restricted_documents():
        raise RuntimeError(
            f"{path.name} is missing but some documents are restricted. Restore it, or keep an empty file "
            "to open every document to all."
        )
    return load_access(path)
