"""Sole writer of the generated catalogue TeX tables and the extension-label
snapshot (WS5 bootstrap migration of the generated catalogues).

Two modes:

    --freeze-extension-labels
        One-time: assigns labels to every manifest class absent from the
        frozen v1 namespaces (`results/css_label_map_v1.json`,
        `results/pbb_label_map_v1.json`) and writes
        `results/catalogue_extension_label_map_v2.json`. Refuses to run if
        that file already exists -- the map is immutable once written.

    (default)
        Performs a fail-closed digest join of `results/catalogue_manifest.json`,
        `results/catalogue_connectivity_audit.jsonl`,
        `results/pbb_lc_audit_v2.jsonl`, both frozen v1 label maps, and the
        frozen v2 extension-label map, then writes
        `paper/2606.02418/css_catalog_tables.tex` (one row per manifest
        representation), `paper/2606.02418/pbb_catalog_tables.tex` (one row
        per manifest class), `paper/2606.02418/all_codes.md`, and
        `results/catalogue_render_index.json`.

No TeX file is ever read back as an input. Every number in the generated
tables traces to the five JSON/JSONL artifacts above.

Examples:
    uv run python scripts/render_catalogue_tables.py --freeze-extension-labels
    uv run python scripts/render_catalogue_tables.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = REPO_ROOT / "results" / "catalogue_manifest.json"
CONNECTIVITY_PATH = REPO_ROOT / "results" / "catalogue_connectivity_audit.jsonl"
LC_PATH = REPO_ROOT / "results" / "pbb_lc_audit_v2.jsonl"
CSS_LABEL_MAP_V1_PATH = REPO_ROOT / "results" / "css_label_map_v1.json"
PBB_LABEL_MAP_V1_PATH = REPO_ROOT / "results" / "pbb_label_map_v1.json"
EXTENSION_LABEL_MAP_V2_PATH = REPO_ROOT / "results" / "catalogue_extension_label_map_v2.json"
# The v2 map is an immutable snapshot.  A later catalogue may consume it as
# its prior label namespace, but must not silently consume a truncated or
# edited replacement.  This is deliberately the map's own byte hash, not the
# freeze-time manifest hash stored inside the map (A2 makes the latter
# provenance-only).
EXTENSION_LABEL_MAP_V2_FROZEN_SHA256 = "c6e861235f7495b909e94a33c654136dc35de2a94e7ed7840c33699ed75c5c4d"

CSS_TEX_PATH = REPO_ROOT / "paper" / "2606.02418" / "css_catalog_tables.tex"
PBB_TEX_PATH = REPO_ROOT / "paper" / "2606.02418" / "pbb_catalog_tables.tex"
ALL_CODES_MD_PATH = REPO_ROOT / "paper" / "2606.02418" / "all_codes.md"
RENDER_INDEX_PATH = REPO_ROOT / "results" / "catalogue_render_index.json"

EXTENSION_LABEL_SCHEMA_VERSION = "catalogue-extension-label-map-v2"
CSS_ENCODER_VERSION = "css-bijective-base26-v1"
PBB_ENCODER_VERSION = "pbb-decimal-v1"
RENDER_INDEX_SCHEMA_VERSION = "catalogue-render-index-v1"


class RenderError(Exception):
    """A fail-closed join/domain/uniqueness check failed."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _load_json(path: Path):
    return json.loads(path.read_text())


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# CSS bijective label encoder/decoder: A..Z, a..z, AA, AB, ..., ZZ, AAA, ...
# ordinal 1-26 -> A-Z; 27-52 -> a-z; 53+ -> bijective base-26 over A-Z
# offset by 26 (so ordinal 53 -> m=27 -> "AA").
# ---------------------------------------------------------------------------

def _bijective_base26_encode(m: int) -> str:
    s = ""
    while m > 0:
        m, rem = divmod(m - 1, 26)
        s = chr(ord("A") + rem) + s
    return s


def _bijective_base26_decode(s: str) -> int:
    m = 0
    for ch in s:
        m = m * 26 + (ord(ch) - ord("A") + 1)
    return m


def css_ordinal_to_label(ordinal: int) -> str:
    if ordinal <= 0:
        raise ValueError(f"ordinal must be positive, got {ordinal}")
    if ordinal <= 26:
        return chr(ord("A") + ordinal - 1)
    if ordinal <= 52:
        return chr(ord("a") + ordinal - 27)
    return _bijective_base26_encode(ordinal - 26)


def css_label_to_ordinal(label: str) -> int:
    # A Campaign-4 primed label (W') names the same ordinal as W; the v1
    # parser strips only the $'$ form, so a bare trailing ' can reach here.
    original = label
    if not isinstance(label, str):
        raise RenderError(f"unparseable CSS label: {label!r}")
    match = re.fullmatch(r"([A-Z]|[a-z]|[A-Z]{2,})('?)", label)
    if match is None:
        raise RenderError(f"unparseable CSS label: {original!r}")
    label = match.group(1)
    if len(label) == 1:
        c = label
        return (ord(c) - ord("A") + 1) if c.isupper() else (ord(c) - ord("a") + 27)
    return _bijective_base26_decode(label) + 26


# ---------------------------------------------------------------------------
# --freeze-extension-labels
# ---------------------------------------------------------------------------

def _max_css_ordinal(entries: list[dict]) -> int:
    values = [css_label_to_ordinal(e["label"]) for e in entries]
    ordinals = set(values)
    if len(ordinals) != len(values):
        raise RenderError(f"v1 CSS labels repeat a base-token ordinal: {values}")
    if ordinals and ordinals != set(range(1, len(ordinals) + 1)):
        raise RenderError(f"v1 CSS label ordinals are not contiguous from 1: {sorted(ordinals)}")
    return max(ordinals) if ordinals else 0


def pbb_label_to_integer(label: str) -> int:
    """The canonical pbb-decimal-v1 token: a positive, unpadded decimal."""
    if not isinstance(label, str) or re.fullmatch(r"[1-9][0-9]*", label) is None:
        raise RenderError(f"unparseable PBB label: {label!r}")
    return int(label)


def _max_pbb_integer(entries: list[dict]) -> int:
    values = [pbb_label_to_integer(e["label"]) for e in entries]
    if len(set(values)) != len(values):
        raise RenderError(f"v1 PBB label integers are not unique: {sorted(values)}")
    return max(values) if values else 0


def extension_record_problems(
    records, css_v1: list[dict] | None = None, pbb_v1: list[dict] | None = None,
) -> list[str]:
    """Validate the exact extension-record schema and label namespaces.

    CSS comparisons use the base-token ordinal, so a prime decoration cannot
    hide a collision.  PBB comparisons use the canonical positive integer.
    Extension records themselves are always unprimed/canonical; only a frozen
    v1 CSS label may carry a prime decoration.
    """
    if not isinstance(records, list):
        return ["extension map records is not a list"]

    problems: list[str] = []
    owners: dict[tuple[str, int, int], str] = {}

    def add_owner(code_type: str, n, digest, label, source: str, allow_css_prime: bool) -> None:
        if type(n) is not int or n <= 0:
            problems.append(f"{source} n is not a positive integer: {n!r}")
            return
        if not isinstance(digest, str) or not digest:
            problems.append(f"{source} digest is not a non-empty string: {digest!r}")
            return
        try:
            if code_type == "css":
                if not allow_css_prime and isinstance(label, str) and "'" in label:
                    raise RenderError(f"extension CSS label must be unprimed: {label!r}")
                ordinal = css_label_to_ordinal(label)
            elif code_type == "pbb":
                ordinal = pbb_label_to_integer(label)
            else:
                problems.append(f"{source} code_type is not 'css' or 'pbb': {code_type!r}")
                return
        except RenderError as exc:
            problems.append(f"{source} {exc}")
            return
        key = (code_type, n, ordinal)
        previous = owners.get(key)
        if previous is not None:
            problems.append(
                f"semantic label collision for {code_type} n={n} ordinal={ordinal}: "
                f"{previous} and {source}"
            )
        else:
            owners[key] = source

    for code_type, entries in (("css", css_v1 or []), ("pbb", pbb_v1 or [])):
        if not isinstance(entries, list):
            problems.append(f"v1 {code_type} map is not a list")
            continue
        for i, entry in enumerate(entries):
            source = f"v1 {code_type} record {i}"
            if not isinstance(entry, dict):
                problems.append(f"{source} is not an object")
                continue
            missing = {"n", "digest", "label"} - set(entry)
            if missing:
                problems.append(f"{source} is missing fields: {sorted(missing)}")
                continue
            add_owner(code_type, entry["n"], entry["digest"], entry["label"], source, True)

    expected_keys = {"code_type", "n", "digest", "label"}
    identities: set[tuple[str, int, str]] = set()
    for i, record in enumerate(records):
        source = f"extension record {i}"
        if not isinstance(record, dict):
            problems.append(f"{source} is not an object")
            continue
        if set(record) != expected_keys:
            problems.append(f"{source} keys differ: {sorted(set(record) ^ expected_keys)}")
            continue
        code_type, n, digest, label = (
            record["code_type"], record["n"], record["digest"], record["label"]
        )
        if isinstance(code_type, str) and type(n) is int and isinstance(digest, str):
            identity = (code_type, n, digest)
            if identity in identities:
                problems.append(f"duplicate extension (code_type,n,digest): {identity}")
            identities.add(identity)
        add_owner(code_type, n, digest, label, source, False)
    return problems


def expected_extension_records(
    manifest: dict, css_v1: list[dict], pbb_v1: list[dict], reserved_map: dict | None = None,
) -> list[dict]:
    """The extension label records the minting rules give for this manifest
    and these v1 maps, sorted by (code_type, n, digest). The freeze writes
    exactly this, and the render and reconcile checks require the frozen map
    to equal it, so a swapped or re-minted label fails.

    ``reserved_map`` is the complete immutable v2 map document.  A later,
    append-only map passes that document, not a detached records subset.  Its
    pinned bytes, metadata, complete record list and codecs are checked before
    any label is reused.  Each reserved digest keeps its label; only genuinely
    new digests get labels after the largest v1 or reserved label in their
    (code_type, n) bucket.  Thus a new digest that sorts before a frozen one
    never shifts the frozen labels."""
    reserved = (
        _validated_reserved_records(reserved_map, css_v1, pbb_v1)
        if reserved_map is not None else []
    )
    v1_css_digests = {e["digest"] for e in css_v1}
    v1_pbb_digests = {e["digest"] for e in pbb_v1}

    css_v1_by_n: dict[int, list[dict]] = {}
    for e in css_v1:
        css_v1_by_n.setdefault(e["n"], []).append(e)
    pbb_v1_by_n: dict[int, list[dict]] = {}
    for e in pbb_v1:
        pbb_v1_by_n.setdefault(e["n"], []).append(e)

    css_extension = sorted(
        (r["n"], r["canonical_digest"])
        for r in manifest["records"]
        if r["family"] == "css" and r["origin"] != "published_core"
    )
    pbb_extension = sorted(
        (r["n"], r["canonical_digest"])
        for r in manifest["records"]
        if r["family"] == "pbb" and r["origin"] != "published_core"
    )
    extension_keys = (
        [("css", n, digest) for n, digest in css_extension]
        + [("pbb", n, digest) for n, digest in pbb_extension]
    )
    if len(set(extension_keys)) != len(extension_keys):
        raise RenderError("manifest extension records repeat a (family, n, canonical_digest)")
    for _, digest in css_extension:
        if digest in v1_css_digests:
            raise RenderError(f"attempted to relabel a frozen CSS digest: {digest}")
    for _, digest in pbb_extension:
        if digest in v1_pbb_digests:
            raise RenderError(f"attempted to relabel a frozen PBB digest: {digest}")

    reserved_by_key = {(e["code_type"], e["n"], e["digest"]): e for e in reserved}
    if len(reserved_by_key) != len(reserved):
        raise RenderError("reserved extension records repeat a (code_type, n, digest)")
    domain = {("css", n, d) for n, d in css_extension} | {("pbb", n, d) for n, d in pbb_extension}
    dropped = sorted(set(reserved_by_key) - domain)
    if dropped:
        raise RenderError(f"reserved extension records left the manifest domain: {dropped[:3]}")

    records = [dict(e) for e in reserved]
    next_css_ordinal = {n: _max_css_ordinal(es) for n, es in css_v1_by_n.items()}
    for e in reserved:
        if e["code_type"] == "css":
            next_css_ordinal[e["n"]] = max(next_css_ordinal.get(e["n"], 0), css_label_to_ordinal(e["label"]))
    for n, digest in css_extension:
        if ("css", n, digest) in reserved_by_key:
            continue
        next_css_ordinal[n] = next_css_ordinal.get(n, 0) + 1
        records.append({
            "code_type": "css", "n": n, "digest": digest,
            "label": css_ordinal_to_label(next_css_ordinal[n]),
        })

    next_pbb_integer = {n: _max_pbb_integer(es) for n, es in pbb_v1_by_n.items()}
    for e in reserved:
        if e["code_type"] == "pbb":
            next_pbb_integer[e["n"]] = max(
                next_pbb_integer.get(e["n"], 0), pbb_label_to_integer(e["label"])
            )
    for n, digest in pbb_extension:
        if ("pbb", n, digest) in reserved_by_key:
            continue
        next_pbb_integer[n] = next_pbb_integer.get(n, 0) + 1
        records.append({
            "code_type": "pbb", "n": n, "digest": digest,
            "label": str(next_pbb_integer[n]),
        })

    record_problems = extension_record_problems(records, css_v1, pbb_v1)
    if record_problems:
        raise RenderError("; ".join(record_problems))
    return sorted(records, key=lambda r: (r["code_type"], r["n"], r["digest"]))


def extension_map_metadata_problems(ext: dict) -> list[str]:
    """Every way the extension map's fields other than ``records`` differ
    from what the freeze writes: the key set, the schema and encoder
    versions, per-family counts equal to the records, and v1-map hashes
    equal to the (immutable) v1 maps on disk. The manifest hash is
    freeze-time provenance only, so it must only be a sha256."""
    if not isinstance(ext, dict):
        return [f"extension map is not an object: {type(ext).__name__}"]
    problems = []
    keys = {"schema_version", "css_encoder_version", "pbb_encoder_version", "source_hashes", "counts", "records"}
    if set(ext) != keys:
        return [f"extension map keys differ: {sorted(set(ext) ^ keys)}"]
    for field, want in (("schema_version", EXTENSION_LABEL_SCHEMA_VERSION),
                        ("css_encoder_version", CSS_ENCODER_VERSION),
                        ("pbb_encoder_version", PBB_ENCODER_VERSION)):
        if ext[field] != want:
            problems.append(f"extension map {field} is {ext[field]!r}, not {want!r}")
    records = ext["records"]
    problems.extend(extension_record_problems(records))
    records_for_counts = records if isinstance(records, list) else []
    counts = {
        family: sum(isinstance(r, dict) and r.get("code_type") == family for r in records_for_counts)
        for family in ("css", "pbb")
    }
    counts_value = ext["counts"]
    counts_typed = (
        isinstance(counts_value, dict)
        and set(counts_value) == {"css", "pbb"}
        and all(
            type(counts_value[family]) is int and counts_value[family] >= 0
            for family in ("css", "pbb")
        )
    )
    if not counts_typed or counts_value != counts:
        problems.append(f"extension map counts {ext['counts']!r} differ from its records {counts!r}")
    hashes = ext["source_hashes"]
    names = {"catalogue_manifest.json", "css_label_map_v1.json", "pbb_label_map_v1.json"}
    if not isinstance(hashes, dict) or set(hashes) != names:
        return problems + ["extension map source_hashes does not name the manifest and the two v1 maps"]
    if not isinstance(hashes["catalogue_manifest.json"], str) or not re.fullmatch(r"[0-9a-f]{64}", hashes["catalogue_manifest.json"]):
        problems.append("extension map source_hashes catalogue_manifest.json is not a sha256")
    for name, path in (("css_label_map_v1.json", CSS_LABEL_MAP_V1_PATH), ("pbb_label_map_v1.json", PBB_LABEL_MAP_V1_PATH)):
        if hashes[name] != _sha256_file(path):
            problems.append(f"extension map source_hashes {name} differs from the v1 map on disk")
    return problems


def _strict_json(value) -> str:
    """Canonical JSON used only for type- and order-sensitive document equality."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _validated_reserved_records(
    reserved_map: dict, css_v1: list[dict], pbb_v1: list[dict],
) -> list[dict]:
    """Return the complete frozen v2 records or fail closed.

    A records subset is insufficient: absent prior records are
    indistinguishable from genuinely new manifest digests and would be
    silently re-minted.  The known immutable v2 file and its pinned byte hash
    therefore anchor the future append operation.
    """
    if not isinstance(reserved_map, dict):
        raise RenderError("reserved extension input must be the complete v2 map document")
    metadata = extension_map_metadata_problems(reserved_map)
    if metadata:
        raise RenderError("invalid reserved extension map: " + "; ".join(metadata))
    if not EXTENSION_LABEL_MAP_V2_PATH.exists():
        raise RenderError(f"immutable reserved extension map is missing: {EXTENSION_LABEL_MAP_V2_PATH}")
    actual_hash = _sha256_file(EXTENSION_LABEL_MAP_V2_PATH)
    if actual_hash != EXTENSION_LABEL_MAP_V2_FROZEN_SHA256:
        raise RenderError(
            "immutable v2 extension map byte hash differs from the pinned snapshot: "
            f"{actual_hash} != {EXTENSION_LABEL_MAP_V2_FROZEN_SHA256}"
        )
    frozen = _load_json(EXTENSION_LABEL_MAP_V2_PATH)
    if _strict_json(css_v1) != _strict_json(_load_json(CSS_LABEL_MAP_V1_PATH)) \
            or _strict_json(pbb_v1) != _strict_json(_load_json(PBB_LABEL_MAP_V1_PATH)):
        raise RenderError("reserved extension map must be combined with its immutable v1 label maps")
    record_problems = extension_record_problems(reserved_map["records"], css_v1, pbb_v1)
    if record_problems:
        raise RenderError("invalid reserved extension records: " + "; ".join(record_problems))
    if _strict_json(reserved_map) != _strict_json(frozen):
        raise RenderError("reserved extension map is not the complete immutable v2 snapshot")
    return [dict(record) for record in reserved_map["records"]]


def freeze_extension_labels() -> dict:
    if EXTENSION_LABEL_MAP_V2_PATH.exists():
        raise RenderError(
            f"{EXTENSION_LABEL_MAP_V2_PATH} already exists; the v2 extension-label "
            "map is immutable and must never be overwritten."
        )

    manifest = _load_json(MANIFEST_PATH)
    css_v1 = _load_json(CSS_LABEL_MAP_V1_PATH)
    pbb_v1 = _load_json(PBB_LABEL_MAP_V1_PATH)
    records = expected_extension_records(manifest, css_v1, pbb_v1)

    doc = {
        "schema_version": EXTENSION_LABEL_SCHEMA_VERSION,
        "css_encoder_version": CSS_ENCODER_VERSION,
        "pbb_encoder_version": PBB_ENCODER_VERSION,
        "source_hashes": {
            "catalogue_manifest.json": _sha256_file(MANIFEST_PATH),
            "css_label_map_v1.json": _sha256_file(CSS_LABEL_MAP_V1_PATH),
            "pbb_label_map_v1.json": _sha256_file(PBB_LABEL_MAP_V1_PATH),
        },
        "counts": {family: sum(r["code_type"] == family for r in records) for family in ("css", "pbb")},
        "records": records,
    }
    EXTENSION_LABEL_MAP_V2_PATH.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return doc


# ---------------------------------------------------------------------------
# Loading + fail-closed domain checks for the render step
# ---------------------------------------------------------------------------

def _load_digest_keyed_jsonl(path: Path, what: str) -> dict[str, dict]:
    by_digest: dict[str, dict] = {}
    for row in _load_jsonl(path):
        d = row["canonical_digest"]
        if d in by_digest:
            raise RenderError(f"duplicate {what} row for digest {d}")
        by_digest[d] = row
    return by_digest


def _check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext) -> None:
    css_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "css"}
    pbb_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "pbb"}
    all_digests = css_digests | pbb_digests

    conn_digests = set(conn_by_digest)
    if conn_digests != all_digests:
        raise RenderError(
            "connectivity domain mismatch: "
            f"missing={len(all_digests - conn_digests)} extra={len(conn_digests - all_digests)}"
        )

    lc_digests = set(lc_by_digest)
    if lc_digests != pbb_digests:
        raise RenderError(
            "LC domain mismatch: "
            f"missing={len(pbb_digests - lc_digests)} extra={len(lc_digests - pbb_digests)}"
        )

    css_core_digests = {
        r["canonical_digest"] for r in manifest["records"]
        if r["family"] == "css" and r["origin"] == "published_core"
    }
    v1_css_digests = {e["digest"] for e in css_v1}
    if v1_css_digests != css_core_digests:
        raise RenderError("css_label_map_v1 domain != manifest published-core CSS subset")

    pbb_core_digests = {
        r["canonical_digest"] for r in manifest["records"]
        if r["family"] == "pbb" and r["origin"] == "published_core"
    }
    v1_pbb_digests = {e["digest"] for e in pbb_v1}
    if v1_pbb_digests != pbb_core_digests:
        raise RenderError("pbb_label_map_v1 domain != manifest published-core PBB subset")

    # The map's source_hashes["catalogue_manifest.json"] is freeze-time
    # provenance only: manifest bytes legitimately change (e.g. added witness
    # fields) without touching the labelled cohort.  What must hold is that
    # the (code_type, n, digest) domain and its labels are unchanged.  A
    # cohort change needs a new versioned map that preserves every v2
    # assignment (expected_extension_records with reserved_map=the complete v2
    # document).
    metadata = extension_map_metadata_problems(ext)
    if metadata:
        raise RenderError("; ".join(metadata))
    ext_keys = {(e["code_type"], e["n"], e["digest"]) for e in ext["records"]}
    if len(ext_keys) != len(ext["records"]):
        raise RenderError("extension label map has duplicate (code_type, n, digest) records")
    for family in ("css", "pbb"):
        got = {key for key in ext_keys if key[0] == family}
        want = {
            (family, r["n"], r["canonical_digest"])
            for r in manifest["records"]
            if r["family"] == family and r["origin"] != "published_core"
        }
        if got != want:
            raise RenderError(
                f"extension label map {family.upper()} domain != manifest non-core "
                f"{family.upper()} (code_type, n, digest) subset: missing={len(want - got)} "
                f"extra={len(got - want)}; a cohort change requires a new versioned "
                "map, never an overwrite of v2"
            )
    # The domain can match while two labels are swapped: the records must
    # be exactly the ones the minting rules give.
    if ext["records"] != expected_extension_records(manifest, css_v1, pbb_v1):
        raise RenderError(
            "extension label map records differ from the minting rules "
            "(expected_extension_records); a label was swapped or re-minted"
        )


def _build_label_lookup(css_v1, pbb_v1, ext) -> tuple[dict[str, str], dict[str, str]]:
    css_labels = {e["digest"]: e["label"] for e in css_v1}
    pbb_labels = {e["digest"]: e["label"] for e in pbb_v1}
    # A displayed label names one code per (family, n): no two digests, in
    # v1 or the extension, may share one.
    owner: dict[tuple, str] = {}
    entries = [("css", e) for e in css_v1] + [("pbb", e) for e in pbb_v1] + [(e["code_type"], e) for e in ext["records"]]
    for family, e in entries:
        key = (family, e["n"], e["label"])
        if key in owner and owner[key] != e["digest"]:
            raise RenderError(f"(family, n, label) {key} names two digests: {owner[key]} and {e['digest']}")
        owner[key] = e["digest"]
    for e in ext["records"]:
        target = css_labels if e["code_type"] == "css" else pbb_labels
        if e["digest"] in target:
            raise RenderError(f"extension label collides with a frozen v1 digest: {e['digest']}")
        target[e["digest"]] = e["label"]
    return css_labels, pbb_labels


# ---------------------------------------------------------------------------
# LaTeX rendering helpers
# ---------------------------------------------------------------------------

def _monomial_latex(x_exp: int, y_exp: int) -> str:
    if x_exp == 0 and y_exp == 0:
        return "1"
    parts = []
    if x_exp == 1:
        parts.append("x")
    elif x_exp > 1:
        parts.append(f"x^{{{x_exp}}}")
    if y_exp == 1:
        parts.append("y")
    elif y_exp > 1:
        parts.append(f"y^{{{y_exp}}}")
    return "".join(parts)


def _poly_latex(terms) -> str:
    if not terms:
        return "0"
    return "{+}".join(_monomial_latex(x, y) for x, y in terms)


def _d_text(value, certainty) -> str:
    if value is None:
        return "?"
    if certainty == "exact":
        return str(value)
    if certainty == "upper_bound":
        return f"$\\leq${value}"
    if certainty == "reported":
        return f"{value}$^{{*}}$"
    raise RenderError(f"unknown distance_certainty: {certainty!r}")


def _fom_text(record: dict) -> str:
    certainty = record["distance_certainty"]
    if certainty == "exact":
        return f"{record['exact_fom']:.1f}"
    if certainty == "upper_bound":
        return f"$\\leq${record['fom_ceiling']:.1f}"
    if certainty == "reported":
        return f"{record['reported_fom']:.1f}$^{{*}}$"
    raise RenderError(f"unknown distance_certainty: {certainty!r}")


def _fom_sort_key(record: dict) -> float:
    certainty = record["distance_certainty"]
    if certainty == "exact":
        return record["exact_fom"]
    if certainty == "upper_bound":
        return record["fom_ceiling"]
    return record["reported_fom"]


def _status_text(conn: dict) -> str:
    if conn["is_connected"]:
        return "conn."
    if conn.get("is_homogeneous_replica"):
        multiplicity = conn["n"] // conn["component_sizes"][0]
        base_label = (
            f"[[{conn['component_sizes'][0]},{conn['component_k'][0]},"
            f"{_d_text(conn['base_distance'], conn['base_distance_certainty'])}]]"
        )
        return f"$=${base_label}$^{{\\oplus{multiplicity}}}$"
    return "decomp.\\ (heterog.)"


def _lc_text(lc: dict) -> str:
    conclusion = lc["lc_conclusion"]
    if conclusion == "proved_css":
        return "CSS"
    if conclusion == "not_found_in_tested_families":
        return "--"
    return "?"


def _dagger(record: dict) -> str:
    return "$^\\dagger$" if record["untrusted"] else ""


# Verification-extension representations carry raw run ids (from
# results/extension_provenance.json); the v1 core carries the paper's campaign
# letters. Show each raw run under a short tag the caption defines.
EXTENSION_CAMPAIGN_TAGS = {"campaign4": "C4", "campaign7d": "C7d", "campaign7e": "C7e"}


def _campaigns_text(record: dict, rep: dict) -> str:
    campaigns = rep.get("campaigns") or []
    if record["origin"] == "verified_extension":
        unknown = [c for c in campaigns if c not in EXTENSION_CAMPAIGN_TAGS]
        if unknown or not campaigns:
            raise RenderError(f"{record['code_id']}: no display tag for raw campaign(s) {unknown or campaigns}")
        campaigns = [EXTENSION_CAMPAIGN_TAGS[c] for c in campaigns]
    return _latex_escape(",".join(campaigns) or "--")


def _representation_fingerprint(rep: dict) -> str:
    payload = {
        "ell": rep["ell"], "m": rep["m"],
        "A_terms": [list(t) for t in rep["A_terms"]],
        "B_terms": [list(t) for t in rep["B_terms"]],
    }
    if rep.get("C_terms") is not None or rep.get("D_terms") is not None:
        payload["C_terms"] = [list(t) for t in (rep.get("C_terms") or [])]
        payload["D_terms"] = [list(t) for t in (rep.get("D_terms") or [])]
    return _sha256_bytes(json.dumps(payload, sort_keys=True).encode())[:16]


def _latex_escape(text: str) -> str:
    return text.replace("_", r"\_") if text else text


# ---------------------------------------------------------------------------
# Row construction
# ---------------------------------------------------------------------------

def _build_css_rows(manifest, conn_by_digest, css_labels) -> dict[int, list[dict]]:
    rows_by_n: dict[int, list[dict]] = {}
    for record in manifest["records"]:
        if record["family"] != "css":
            continue
        digest = record["canonical_digest"]
        label = css_labels[digest]
        conn = conn_by_digest[digest]
        seen_fingerprints: set[str] = set()
        for rep in record["representations"]:
            fingerprint = _representation_fingerprint(rep)
            if fingerprint in seen_fingerprints:
                raise RenderError(f"{record['code_id']}: duplicate representation fingerprint {fingerprint}")
            seen_fingerprints.add(fingerprint)
            row = {
                "n": record["n"],
                "digest": digest,
                "fingerprint": fingerprint,
                "label_raw": label,
                "label_ordinal": css_label_to_ordinal(label),
                "label_text": label + _dagger(record),
                "ell": rep["ell"], "m": rep["m"],
                "A": _poly_latex(rep["A_terms"]), "B": _poly_latex(rep["B_terms"]),
                "k": record["k"],
                "d_text": _d_text(record["distance_value"], record["distance_certainty"]),
                "fom_text": _fom_text(record),
                "fom_sort": _fom_sort_key(record),
                "status": _status_text(conn),
                "pattern": _latex_escape(rep.get("pattern") or "--"),
                "campaigns": _campaigns_text(record, rep),
                "is_connected": conn["is_connected"],
                "is_decomposable": conn["is_decomposable"],
            }
            rows_by_n.setdefault(record["n"], []).append(row)
    for n, rows in rows_by_n.items():
        rows.sort(key=lambda r: (-r["fom_sort"], r["label_ordinal"], r["ell"], r["m"], r["A"], r["B"]))
    return rows_by_n


def _build_pbb_rows(manifest, conn_by_digest, lc_by_digest, pbb_labels) -> dict[int, list[dict]]:
    rows_by_n: dict[int, list[dict]] = {}
    for record in manifest["records"]:
        if record["family"] != "pbb":
            continue
        digest = record["canonical_digest"]
        label = pbb_labels[digest]
        conn = conn_by_digest[digest]
        lc = lc_by_digest[digest]
        rep = record["primary_representation"]
        row = {
            "n": record["n"],
            "digest": digest,
            "label_raw": label,
            "label_int": int(label),
            "label_text": label + _dagger(record),
            "ell": rep["ell"], "m": rep["m"],
            "A": _poly_latex(rep["A_terms"]), "B": _poly_latex(rep["B_terms"]),
            "C": _poly_latex(rep["C_terms"] or []), "D": _poly_latex(rep["D_terms"] or []),
            "k": record["k"],
            "d_text": _d_text(record["distance_value"], record["distance_certainty"]),
            "fom_text": _fom_text(record),
            "fom_sort": _fom_sort_key(record),
            "status": _status_text(conn),
            "lc": _lc_text(lc),
            "is_connected": conn["is_connected"],
            "is_decomposable": conn["is_decomposable"],
            "lc_conclusion": lc["lc_conclusion"],
        }
        rows_by_n.setdefault(record["n"], []).append(row)
    for n, rows in rows_by_n.items():
        rows.sort(key=lambda r: (-r["fom_sort"], r["label_int"]))
    return rows_by_n


# ---------------------------------------------------------------------------
# TeX writers
# ---------------------------------------------------------------------------

CSS_COLUMNS = [
    ("Cl.", "c"), (r"$(\ell,m)$", "l"), (r"$A(x,y)$", "l"), (r"$B(x,y)$", "l"),
    ("$k$", "c"), ("$d$", "c"), (r"$\FOM$", "c"), ("Conn.", "l"), ("Pat.", "c"), ("Camp.", "c"),
]

PBB_COLUMNS = [
    ("Cl.", "c"), (r"$(\ell,m)$", "l"), (r"$A(x,y)$", "l"), (r"$B(x,y)$", "l"),
    (r"$C(x,y)$", "l"), (r"$D(x,y)$", "l"), ("$k$", "c"), ("$d$", "c"), (r"$\FOM$", "c"),
    ("Conn.", "l"), ("LC", "c"),
]

CSS_CAPTION_LEGEND = (
    r"Sorted by $\FOM = kd^2/n$ descending (ties broken by class label, then "
    r"$(\ell,m)$, then $A$, $B$). "
    r"$d$/$\FOM$: plain = certified exact; $\leq$ = certified upper bound (MILP "
    r"incumbent or structural argument); $^{*}$ = reported legacy value, not "
    r"independently certified by this audit. The per-code certification method "
    r"(e.g.\ MILP or exhaustive low-weight search) is recorded in the "
    r"machine-readable catalogue manifest. "
    r"Cl.: BLISS equivalence class (frozen catalogue label); rows sharing a "
    r"label are different polynomial presentations of the same code. "
    r"$^\dagger$ = untrusted distance estimate ($d/\sqrt{n} > 1.2$). "
    r"Conn.: \emph{conn.}\ = connectivity-audit-certified indecomposable; "
    r"$=[[n_0,k_0,d_0]]^{\oplus m}$ = certified homogeneous direct-sum replica "
    r"of the stated base code with multiplicity $m$; "
    r"\emph{decomp.\ (heterog.)} = decomposable but not a certified homogeneous "
    r"replica. Pat./Camp.: structural pattern and originating campaign(s) "
    r"where recorded. Verification-extension rows have no pattern tag (``--''); "
    r"their Camp.\ entry names the raw run they come from (C4 = Campaign~4 "
    r"mixed-monomial run), and the manifest records the raw source rows."
)

PBB_CAPTION_LEGEND = (
    r"Sorted by $\FOM = kd^2/n$ descending (ties broken by class label). "
    r"$d$/$\FOM$: plain = certified exact; $\leq$ = certified upper bound "
    r"(validated logical-operator witness from a MILP incumbent or a BP-OSD "
    r"heuristic search); $^{*}$ = reported legacy value, not independently "
    r"certified by this audit. The per-code certification method is recorded "
    r"in the machine-readable catalogue manifest. "
    r"$^\dagger$ = lower-confidence upper bound ($1.5 \leq d/\sqrt{n} < 2.5$, "
    r"the PARTIAL trust level of the original verification). "
    r"Conn.: as in the CSS tables. "
    r"LC: \emph{CSS} = proved Clifford-equivalent to a CSS code under the "
    r"tested single-qubit patterns (uniform Hadamard, uniform $S$, or "
    r"non-uniform $H,S$); ``--'' = not found CSS-equivalent under those "
    r"tested patterns (this does \emph{not} prove genuine non-CSS-ness); "
    r"non-uniform $\{SH,HSH\}$ and mixed-macro-class per-qubit patterns are "
    r"not exhaustively tested by any of the three checks."
)


def _tabular_spec(columns) -> str:
    return "".join(align for _, align in columns)


def _render_table(columns, rows, row_fn, caption: str, label: str, tiny: bool = False) -> str:
    # A page-breaking full-width longtable, never a float: a table* is one
    # unbreakable box, and LaTeX silently clips every row past the page end
    # ("Float too large for page"). revtex4-2's longtable* spans both columns.
    header = " & ".join(header for header, _ in columns) + r" \\"
    lines = [r"\begingroup", r"\tiny" if tiny else r"\scriptsize", r"\setlength{\LTcapwidth}{\textwidth}"]
    lines.append(rf"\begin{{longtable*}}{{@{{\extracolsep{{\fill}}}}{_tabular_spec(columns)}}}")
    lines.append(rf"\caption{{{caption}}}\label{{{label}}}\\")
    lines.extend([r"\toprule", header, r"\midrule", r"\endfirsthead"])
    lines.append(rf"\multicolumn{{{len(columns)}}}{{l}}{{\emph{{Table~\ref{{{label}}} (continued)}}}}\\")
    lines.extend([r"\toprule", header, r"\midrule", r"\endhead"])
    for row in rows:
        lines.append(" & ".join(row_fn(row)) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable*}")
    lines.append(r"\endgroup")
    return "\n".join(lines)


def _css_row_cells(row: dict) -> list[str]:
    return [
        row["label_text"], f"$({row['ell']},{row['m']})$", f"${row['A']}$", f"${row['B']}$",
        str(row["k"]), row["d_text"], row["fom_text"], row["status"], row["pattern"], row["campaigns"],
    ]


def _pbb_row_cells(row: dict) -> list[str]:
    return [
        row["label_text"], f"$({row['ell']},{row['m']})$", f"${row['A']}$", f"${row['B']}$",
        f"${row['C']}$", f"${row['D']}$", str(row["k"]), row["d_text"], row["fom_text"],
        row["status"], row["lc"],
    ]


def render_css_tex(rows_by_n: dict[int, list[dict]]) -> str:
    blocks = []
    for n in sorted(rows_by_n):
        rows = rows_by_n[n]
        n_classes = len({r["digest"] for r in rows})
        caption = (
            rf"All catalogued codes at $n = {n}$ ({len(rows)} polynomial "
            rf"representations, {n_classes} distinct BLISS classes). {CSS_CAPTION_LEGEND}"
        )
        blocks.append(_render_table(CSS_COLUMNS, rows, _css_row_cells, caption, f"tab:cat{n}"))
    return "\n\n".join(blocks) + "\n"


def render_pbb_tex(rows_by_n: dict[int, list[dict]]) -> str:
    blocks = []
    for n in sorted(rows_by_n):
        rows = rows_by_n[n]
        caption = (
            rf"All catalogued non-CSS PBB codes at $n = {n}$ ({len(rows)} distinct "
            rf"BLISS classes, one row per class). {PBB_CAPTION_LEGEND}"
        )
        blocks.append(_render_table(PBB_COLUMNS, rows, _pbb_row_cells, caption, f"tab:pbb_cat{n}", tiny=True))
    return "\n\n".join(blocks) + "\n"


def render_all_codes_md(css_rows_by_n: dict[int, list[dict]], pbb_rows_by_n: dict[int, list[dict]]) -> str:
    lines = ["# All catalogued codes", "", "Generated by `scripts/render_catalogue_tables.py`. "
             "One row per class (CSS classes may have multiple polynomial representations; "
             "see `css_catalog_tables.tex` for all of them).", ""]

    lines.append("## CSS classes")
    lines.append("")
    lines.append("| Label | n | k | d | FOM | Conn. | Reps | Digest |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for n in sorted(css_rows_by_n):
        by_digest: dict[str, dict] = {}
        for row in css_rows_by_n[n]:
            by_digest.setdefault(row["digest"], row)
        rep_counts: dict[str, int] = {}
        for row in css_rows_by_n[n]:
            rep_counts[row["digest"]] = rep_counts.get(row["digest"], 0) + 1
        for digest, row in sorted(by_digest.items(), key=lambda kv: (-kv[1]["fom_sort"], kv[1]["label_ordinal"])):
            lines.append(
                f"| {row['label_raw']} | {n} | {row['k']} | {row['d_text']} | {row['fom_text']} | "
                f"{row['status']} | {rep_counts[digest]} | `{digest}` |"
            )
    lines.append("")

    lines.append("## PBB classes")
    lines.append("")
    lines.append("| Label | n | k | d | FOM | Conn. | LC | Digest |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for n in sorted(pbb_rows_by_n):
        for row in pbb_rows_by_n[n]:
            lines.append(
                f"| {row['label_raw']} | {n} | {row['k']} | {row['d_text']} | {row['fom_text']} | "
                f"{row['status']} | {row['lc']} | `{row['digest']}` |"
            )
    lines.append("")
    return "\n".join(lines)


def build_render_index(css_rows_by_n, pbb_rows_by_n, source_hashes) -> dict:
    index: dict = {
        "schema_version": RENDER_INDEX_SCHEMA_VERSION,
        "source_hashes": source_hashes,
        "css_table": {}, "pbb_table": {},
    }
    for n, rows in sorted(css_rows_by_n.items()):
        index["css_table"][str(n)] = [
            {
                "row_ordinal": i, "digest": row["digest"], "representation_fingerprint": row["fingerprint"],
                "label": row["label_raw"], "distance_value_text": row["d_text"],
                "is_connected": row["is_connected"], "is_decomposable": row["is_decomposable"],
            }
            for i, row in enumerate(rows)
        ]
    for n, rows in sorted(pbb_rows_by_n.items()):
        index["pbb_table"][str(n)] = [
            {
                "row_ordinal": i, "digest": row["digest"], "label": row["label_raw"],
                "distance_value_text": row["d_text"], "is_connected": row["is_connected"],
                "is_decomposable": row["is_decomposable"], "lc_conclusion": row["lc_conclusion"],
            }
            for i, row in enumerate(rows)
        ]
    return index


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def render_outputs() -> tuple[dict[Path, str], dict]:
    """The four rendered files as {path: text}, plus row counts. Writes
    nothing, so the reconciliation gate can render in memory and compare
    the bytes on disk."""
    manifest = _load_json(MANIFEST_PATH)
    conn_by_digest = _load_digest_keyed_jsonl(CONNECTIVITY_PATH, "connectivity")
    lc_by_digest = _load_digest_keyed_jsonl(LC_PATH, "LC")
    css_v1 = _load_json(CSS_LABEL_MAP_V1_PATH)
    pbb_v1 = _load_json(PBB_LABEL_MAP_V1_PATH)
    if not EXTENSION_LABEL_MAP_V2_PATH.exists():
        raise RenderError(
            f"{EXTENSION_LABEL_MAP_V2_PATH} does not exist; run "
            "`render_catalogue_tables.py --freeze-extension-labels` once first."
        )
    ext = _load_json(EXTENSION_LABEL_MAP_V2_PATH)

    # Normal rendering consumes the immutable v2 snapshot too.  Pin its bytes
    # here so a coordinated manifest/map rewrite cannot masquerade as a valid
    # cohort change; expansion requires a new versioned map.
    _validated_reserved_records(ext, css_v1, pbb_v1)
    _check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)
    css_labels, pbb_labels = _build_label_lookup(css_v1, pbb_v1, ext)

    css_rows_by_n = _build_css_rows(manifest, conn_by_digest, css_labels)
    pbb_rows_by_n = _build_pbb_rows(manifest, conn_by_digest, lc_by_digest, pbb_labels)

    css_manifest_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "css"}
    css_rendered_digests = {row["digest"] for rows in css_rows_by_n.values() for row in rows}
    if css_rendered_digests != css_manifest_digests:
        raise RenderError("rendered CSS digest set does not equal the manifest CSS digest set")
    css_rendered_rep_count = sum(len(rows) for rows in css_rows_by_n.values())
    css_manifest_rep_count = sum(len(r["representations"]) for r in manifest["records"] if r["family"] == "css")
    if css_rendered_rep_count != css_manifest_rep_count:
        raise RenderError(
            f"rendered CSS row count {css_rendered_rep_count} != manifest representation "
            f"count {css_manifest_rep_count}"
        )

    pbb_manifest_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "pbb"}
    pbb_rendered_digests = {row["digest"] for rows in pbb_rows_by_n.values() for row in rows}
    if pbb_rendered_digests != pbb_manifest_digests:
        raise RenderError("rendered PBB digest set does not equal the manifest PBB digest set")

    css_tex = render_css_tex(css_rows_by_n)
    pbb_tex = render_pbb_tex(pbb_rows_by_n)
    all_codes_md = render_all_codes_md(css_rows_by_n, pbb_rows_by_n)

    source_hashes = {
        "catalogue_manifest.json": _sha256_file(MANIFEST_PATH),
        "catalogue_connectivity_audit.jsonl": _sha256_file(CONNECTIVITY_PATH),
        "pbb_lc_audit_v2.jsonl": _sha256_file(LC_PATH),
        "css_label_map_v1.json": _sha256_file(CSS_LABEL_MAP_V1_PATH),
        "pbb_label_map_v1.json": _sha256_file(PBB_LABEL_MAP_V1_PATH),
        "catalogue_extension_label_map_v2.json": _sha256_file(EXTENSION_LABEL_MAP_V2_PATH),
    }
    render_index = build_render_index(css_rows_by_n, pbb_rows_by_n, source_hashes)

    outputs = {
        CSS_TEX_PATH: css_tex,
        PBB_TEX_PATH: pbb_tex,
        ALL_CODES_MD_PATH: all_codes_md,
        RENDER_INDEX_PATH: json.dumps(render_index, indent=2, sort_keys=True) + "\n",
    }
    stats = {
        "css_representations": css_rendered_rep_count,
        "css_classes": len(css_manifest_digests),
        "pbb_classes": len(pbb_manifest_digests),
    }
    return outputs, stats


def render() -> dict:
    outputs, stats = render_outputs()
    for path, text in outputs.items():
        path.write_text(text)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-extension-labels", action="store_true")
    args = parser.parse_args()

    if args.freeze_extension_labels:
        doc = freeze_extension_labels()
        print(
            f"Wrote {EXTENSION_LABEL_MAP_V2_PATH}: {doc['counts']['css']} CSS + "
            f"{doc['counts']['pbb']} PBB extension labels"
        )
        return

    stats = render()
    print(
        f"Wrote {CSS_TEX_PATH} ({stats['css_representations']} rows, {stats['css_classes']} classes), "
        f"{PBB_TEX_PATH} ({stats['pbb_classes']} rows), {ALL_CODES_MD_PATH}, {RENDER_INDEX_PATH}"
    )


if __name__ == "__main__":
    main()
