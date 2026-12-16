"""Tests for scripts/render_catalogue_tables.py (WS5 catalogue table renderer)."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "render_catalogue_tables", REPO_ROOT / "scripts" / "render_catalogue_tables.py"
)
rct = importlib.util.module_from_spec(_spec)
sys.modules["render_catalogue_tables"] = rct
_spec.loader.exec_module(rct)


# ---------------------------------------------------------------------------
# CSS bijective label codec
# ---------------------------------------------------------------------------

class TestCssLabelCodec:
    def test_round_trip_over_a_wide_range(self):
        for ordinal in range(1, 500):
            label = rct.css_ordinal_to_label(ordinal)
            assert rct.css_label_to_ordinal(label) == ordinal

    def test_tier_boundaries_are_distinct_and_round_trip(self):
        for ordinal in (1, 26, 27, 52, 53, 78, 700):
            label = rct.css_ordinal_to_label(ordinal)
            assert rct.css_label_to_ordinal(label) == ordinal

    def test_single_upper_and_lower_labels_use_expected_tiers(self):
        assert rct.css_ordinal_to_label(1) == "A"
        assert rct.css_ordinal_to_label(26) == "Z"
        assert rct.css_ordinal_to_label(27) == "a"
        assert rct.css_ordinal_to_label(52) == "z"
        assert rct.css_ordinal_to_label(53).isupper()
        assert len(rct.css_ordinal_to_label(53)) == 2

    def test_zero_or_negative_ordinal_rejected(self):
        with pytest.raises(ValueError):
            rct.css_ordinal_to_label(0)

    def test_primed_label_names_the_unprimed_ordinal(self):
        # A single legacy Campaign-4 prime is decoration on the base token.
        assert rct.css_label_to_ordinal("W'") == rct.css_label_to_ordinal("W") == 23
        assert rct.css_label_to_ordinal("AA'") == rct.css_label_to_ordinal("AA") == 53
        for label in ("'", "AA''"):
            with pytest.raises(rct.RenderError):
                rct.css_label_to_ordinal(label)

    def test_unparseable_label_raises_render_error(self):
        for label in ("1", "", "Aa", "É", "Δ"):
            with pytest.raises(rct.RenderError):
                rct.css_label_to_ordinal(label)


class TestMaxCssOrdinal:
    def test_contiguous_ordinals_return_max(self):
        entries = [{"label": "A"}, {"label": "B"}, {"label": "C"}]
        assert rct._max_css_ordinal(entries) == 3

    def test_non_contiguous_ordinals_raise(self):
        entries = [{"label": "A"}, {"label": "C"}]
        with pytest.raises(rct.RenderError):
            rct._max_css_ordinal(entries)

    def test_duplicate_base_ordinal_with_prime_decoration_raises(self):
        entries = [{"label": "A"}, {"label": "A'"}]
        with pytest.raises(rct.RenderError, match="repeat a base-token ordinal"):
            rct._max_css_ordinal(entries)

    def test_empty_returns_zero(self):
        assert rct._max_css_ordinal([]) == 0


class TestMaxPbbInteger:
    def test_unique_integers_return_max(self):
        entries = [{"label": "1"}, {"label": "5"}, {"label": "3"}]
        assert rct._max_pbb_integer(entries) == 5

    def test_duplicate_integers_raise(self):
        entries = [{"label": "1"}, {"label": "1"}]
        with pytest.raises(rct.RenderError):
            rct._max_pbb_integer(entries)

    def test_empty_returns_zero(self):
        assert rct._max_pbb_integer([]) == 0

    @pytest.mark.parametrize("label", ["+1", "-1", "0", "01", "1.0", " 1"])
    def test_noncanonical_integer_rejected(self, label):
        with pytest.raises(rct.RenderError, match="unparseable PBB label"):
            rct.pbb_label_to_integer(label)


# ---------------------------------------------------------------------------
# LaTeX rendering helpers
# ---------------------------------------------------------------------------

class TestMonomialAndPolyLatex:
    def test_constant_term(self):
        assert rct._monomial_latex(0, 0) == "1"

    def test_linear_terms_have_no_exponent(self):
        assert rct._monomial_latex(1, 0) == "x"
        assert rct._monomial_latex(0, 1) == "y"

    def test_higher_powers_get_braced_exponent(self):
        assert rct._monomial_latex(3, 2) == "x^{3}y^{2}"

    def test_poly_joins_with_plus_macro(self):
        assert rct._poly_latex([(0, 0), (0, 1), (3, 0)]) == "1{+}y{+}x^{3}"

    def test_empty_poly_is_zero(self):
        assert rct._poly_latex([]) == "0"


class TestDText:
    def test_exact_is_plain(self):
        assert rct._d_text(12, "exact") == "12"

    def test_upper_bound_uses_leq_macro(self):
        assert rct._d_text(14, "upper_bound") == "$\\leq$14"

    def test_reported_gets_asterisk(self):
        assert rct._d_text(6, "reported") == "6$^{*}$"

    def test_missing_value_is_placeholder(self):
        assert rct._d_text(None, None) == "?"

    def test_unknown_certainty_raises(self):
        with pytest.raises(rct.RenderError):
            rct._d_text(1, "bogus")


class TestFomText:
    def test_exact_formats_one_decimal(self):
        record = {"distance_certainty": "exact", "exact_fom": 12.0}
        assert rct._fom_text(record) == "12.0"

    def test_upper_bound_uses_leq_and_ceiling(self):
        record = {"distance_certainty": "upper_bound", "fom_ceiling": 6.666666666666667}
        assert rct._fom_text(record) == "$\\leq$6.7"

    def test_reported_gets_asterisk(self):
        record = {"distance_certainty": "reported", "reported_fom": 6.0}
        assert rct._fom_text(record) == "6.0$^{*}$"


class TestStatusText:
    def test_connected_is_conn(self):
        assert rct._status_text({"is_connected": True}) == "conn."

    def test_homogeneous_replica_shows_base_label_and_multiplicity(self):
        conn = {
            "is_connected": False, "is_homogeneous_replica": True, "n": 288,
            "component_sizes": [144, 144], "component_k": [12, 12],
            "base_distance": 12, "base_distance_certainty": "exact",
        }
        assert rct._status_text(conn) == "$=$[[144,12,12]]$^{\\oplus2}$"

    def test_heterogeneous_decomposable_has_no_base_label(self):
        conn = {"is_connected": False, "is_homogeneous_replica": False}
        assert rct._status_text(conn) == "decomp.\\ (heterog.)"

    def test_replica_with_unavailable_base_distance_has_no_none_string(self):
        conn = {
            "is_connected": False, "is_homogeneous_replica": True, "n": 72,
            "component_sizes": [36, 36], "component_k": [8, 8],
            "base_distance": None, "base_distance_certainty": None,
        }
        text = rct._status_text(conn)
        assert "None" not in text
        assert text == "$=$[[36,8,?]]$^{\\oplus2}$"


class TestLcText:
    def test_proved_css(self):
        assert rct._lc_text({"lc_conclusion": "proved_css"}) == "CSS"

    def test_not_found(self):
        assert rct._lc_text({"lc_conclusion": "not_found_in_tested_families"}) == "--"

    def test_unknown_is_question_mark(self):
        assert rct._lc_text({"lc_conclusion": "bogus"}) == "?"


class TestRepresentationFingerprint:
    def test_css_fingerprint_ignores_metadata_fields(self):
        rep1 = {"ell": 12, "m": 6, "A_terms": [[0, 0]], "B_terms": [[1, 0]], "pattern": "XY"}
        rep2 = {"ell": 12, "m": 6, "A_terms": [[0, 0]], "B_terms": [[1, 0]], "pattern": None}
        assert rct._representation_fingerprint(rep1) == rct._representation_fingerprint(rep2)

    def test_different_polynomials_have_different_fingerprints(self):
        rep1 = {"ell": 12, "m": 6, "A_terms": [[0, 0]], "B_terms": [[1, 0]]}
        rep2 = {"ell": 12, "m": 6, "A_terms": [[0, 0]], "B_terms": [[2, 0]]}
        assert rct._representation_fingerprint(rep1) != rct._representation_fingerprint(rep2)

    def test_duplicate_representation_within_a_class_raises(self):
        rep = {"ell": 12, "m": 6, "A_terms": [[0, 0]], "B_terms": [[1, 0]], "C_terms": None, "D_terms": None}
        manifest = {"records": [{
            "family": "css", "code_id": "dup-test", "origin": "published_core", "n": 72, "k": 1,
            "canonical_digest": "deadbeef",
            "distance_value": 1, "distance_certainty": "exact", "exact_fom": 1.0,
            "untrusted": False,
            "representations": [dict(rep), dict(rep)],
        }]}
        conn_by_digest = {"deadbeef": {"is_connected": True, "is_decomposable": False}}
        with pytest.raises(rct.RenderError, match="duplicate representation fingerprint"):
            rct._build_css_rows(manifest, conn_by_digest, {"deadbeef": "A"})


# ---------------------------------------------------------------------------
# Fail-closed domain checks
# ---------------------------------------------------------------------------

def _valid_domain_fixture():
    manifest = {"records": [
        {"family": "css", "n": 72, "canonical_digest": "c1", "origin": "published_core"},
        {"family": "css", "n": 72, "canonical_digest": "c2", "origin": "verified_extension"},
        {"family": "pbb", "n": 36, "canonical_digest": "p1", "origin": "published_core"},
        {"family": "pbb", "n": 36, "canonical_digest": "p2", "origin": "verified_extension"},
    ]}
    conn_by_digest = {"c1": {}, "c2": {}, "p1": {}, "p2": {}}
    lc_by_digest = {"p1": {}, "p2": {}}
    css_v1 = [{"digest": "c1", "n": 72, "label": "A"}]
    pbb_v1 = [{"digest": "p1", "n": 36, "label": "1"}]
    ext = {
        "schema_version": rct.EXTENSION_LABEL_SCHEMA_VERSION,
        "css_encoder_version": rct.CSS_ENCODER_VERSION,
        "pbb_encoder_version": rct.PBB_ENCODER_VERSION,
        "source_hashes": {
            # Freeze-time provenance only; deliberately stale here.
            "catalogue_manifest.json": "0" * 64,
            "css_label_map_v1.json": rct._sha256_file(rct.CSS_LABEL_MAP_V1_PATH),
            "pbb_label_map_v1.json": rct._sha256_file(rct.PBB_LABEL_MAP_V1_PATH),
        },
        "records": [
            {"code_type": "css", "n": 72, "digest": "c2", "label": "B"},
            {"code_type": "pbb", "n": 36, "digest": "p2", "label": "2"},
        ],
    }
    _recount(ext)
    return manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext


def _recount(ext):
    """Set the per-family counts the freeze writes for these records."""
    ext["counts"] = {family: sum(r["code_type"] == family for r in ext["records"]) for family in ("css", "pbb")}


class TestCheckDomains:
    def test_valid_fixture_does_not_raise(self):
        rct._check_domains(*_valid_domain_fixture())

    def test_missing_connectivity_row_raises(self):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        del conn_by_digest["c2"]
        with pytest.raises(rct.RenderError, match="connectivity domain mismatch"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    def test_extra_connectivity_row_raises(self):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        conn_by_digest["extra"] = {}
        with pytest.raises(rct.RenderError, match="connectivity domain mismatch"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    def test_missing_lc_row_raises(self):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        del lc_by_digest["p2"]
        with pytest.raises(rct.RenderError, match="LC domain mismatch"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    def test_css_v1_covering_a_non_core_digest_raises(self):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        css_v1.append({"digest": "c2"})
        with pytest.raises(rct.RenderError, match="css_label_map_v1 domain"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    def test_extension_map_missing_a_non_core_css_digest_raises(self):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        ext["records"] = [r for r in ext["records"] if r["code_type"] != "css"]
        _recount(ext)
        with pytest.raises(rct.RenderError, match="extension label map CSS domain"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    def test_swapped_extension_labels_raise(self):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        manifest["records"].append({"family": "pbb", "n": 36, "canonical_digest": "p3", "origin": "verified_extension"})
        conn_by_digest["p3"], lc_by_digest["p3"] = {}, {}
        # Minting gives p2 -> "2", p3 -> "3"; the domain matches but the labels are swapped.
        ext["records"] += [{"code_type": "pbb", "n": 36, "digest": "p3", "label": "2"}]
        ext["records"][1]["label"] = "3"
        _recount(ext)
        with pytest.raises(rct.RenderError, match="differ from the minting rules"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    def test_committed_extension_map_equals_the_minting_rules(self):
        ext = json.loads(rct.EXTENSION_LABEL_MAP_V2_PATH.read_text())
        manifest = json.loads(rct.MANIFEST_PATH.read_text())
        css_v1 = json.loads(rct.CSS_LABEL_MAP_V1_PATH.read_text())
        pbb_v1 = json.loads(rct.PBB_LABEL_MAP_V1_PATH.read_text())
        assert ext["records"] == rct.expected_extension_records(manifest, css_v1, pbb_v1)

    def test_extension_map_missing_a_non_core_pbb_digest_raises(self):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        ext["records"] = [r for r in ext["records"] if r["code_type"] != "pbb"]
        _recount(ext)
        with pytest.raises(rct.RenderError, match="extension label map PBB domain"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    @pytest.mark.parametrize("mutate,match", [
        (lambda ext: ext.update(schema_version="bogus"), "schema_version"),
        (lambda ext: ext.update(css_encoder_version="bogus"), "css_encoder_version"),
        (lambda ext: ext.update(pbb_encoder_version="bogus"), "pbb_encoder_version"),
        (lambda ext: ext.update(counts={"css": 0, "pbb": 0}), "counts"),
        (lambda ext: ext.update(counts={"css": 1.0, "pbb": 1}), "counts"),
        (lambda ext: ext["source_hashes"].update({"pbb_label_map_v1.json": "0" * 64}), "pbb_label_map_v1.json differs"),
        (lambda ext: ext["source_hashes"].update({"catalogue_manifest.json": "stale"}), "not a sha256"),
        (lambda ext: ext["source_hashes"].pop("css_label_map_v1.json"), "source_hashes does not name"),
        (lambda ext: ext.update(extra=1), "keys differ"),
        (lambda ext: ext.pop("counts"), "keys differ"),
    ])
    def test_extension_map_metadata_off_the_freeze_raises(self, mutate, match):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        mutate(ext)
        with pytest.raises(rct.RenderError, match=match):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    def test_committed_extension_map_metadata_matches_the_freeze(self):
        ext = json.loads(rct.EXTENSION_LABEL_MAP_V2_PATH.read_text())
        assert rct.extension_map_metadata_problems(ext) == []

    @pytest.mark.parametrize("code_type,label", [
        ("css", "É"),
        ("css", "B'"),
        ("pbb", "+2"),
        ("pbb", "02"),
    ])
    def test_noncanonical_extension_labels_raise(self, code_type, label):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        record = next(r for r in ext["records"] if r["code_type"] == code_type)
        record["label"] = label
        with pytest.raises(rct.RenderError, match="unparseable|unprimed"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)

    def test_extension_record_with_extra_field_raises(self):
        manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext = _valid_domain_fixture()
        ext["records"][0]["alias"] = "B"
        with pytest.raises(rct.RenderError, match="keys differ"):
            rct._check_domains(manifest, conn_by_digest, lc_by_digest, css_v1, pbb_v1, ext)


class TestReservedExtensionRecords:
    """A later map must pass the complete immutable v2 document."""

    def _committed(self):
        manifest = json.loads(rct.MANIFEST_PATH.read_text())
        css_v1 = json.loads(rct.CSS_LABEL_MAP_V1_PATH.read_text())
        pbb_v1 = json.loads(rct.PBB_LABEL_MAP_V1_PATH.read_text())
        v2 = json.loads(rct.EXTENSION_LABEL_MAP_V2_PATH.read_text())
        return manifest, css_v1, pbb_v1, v2

    def test_complete_reserved_v2_map_gives_the_committed_records(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        assert rct.expected_extension_records(
            manifest, css_v1, pbb_v1, reserved_map=v2
        ) == v2["records"]
        assert rct.expected_extension_records(manifest, css_v1, pbb_v1) == v2["records"]

    @pytest.mark.parametrize("code_type", ["css", "pbb"])
    def test_a_new_digest_sorting_first_keeps_every_v2_label(self, code_type):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        v2_records = v2["records"]
        n = next(record["n"] for record in v2_records if record["code_type"] == code_type)
        manifest["records"].append({
            "family": code_type,
            "n": n,
            "canonical_digest": "0" * 64,
            "origin": "verified_extension",
        })
        records = rct.expected_extension_records(
            manifest, css_v1, pbb_v1, reserved_map=v2
        )
        new = [r for r in records if r["digest"] == "0" * 64]
        assert [r for r in records if r["digest"] != "0" * 64] == v2_records
        v1 = css_v1 if code_type == "css" else pbb_v1
        reserved = [e for e in v2_records if e["code_type"] == code_type]
        labels = [e["label"] for e in v1 + reserved if e["n"] == n]
        if code_type == "css":
            label = rct.css_ordinal_to_label(max(map(rct.css_label_to_ordinal, labels)) + 1)
        else:
            label = str(max(map(rct.pbb_label_to_integer, labels)) + 1)
        assert new == [{
            "code_type": code_type,
            "n": n,
            "digest": "0" * 64,
            "label": label,
        }]
        # Without the reservation the new digest takes a frozen label.
        assert rct.expected_extension_records(manifest, css_v1, pbb_v1) != records

    def test_omitting_a_record_and_recomputing_counts_raises(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        truncated = copy.deepcopy(v2)
        truncated["records"].pop(0)
        _recount(truncated)
        with pytest.raises(rct.RenderError, match="complete immutable v2 snapshot"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=truncated
            )

    def test_detached_records_list_is_not_a_reserved_map(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        with pytest.raises(rct.RenderError, match="complete v2 map document"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=v2["records"]
            )

    def test_a_reserved_record_outside_the_future_domain_raises(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        omitted = v2["records"][0]
        manifest["records"] = [
            r for r in manifest["records"]
            if not (
                r["family"] == omitted["code_type"]
                and r["n"] == omitted["n"]
                and r["canonical_digest"] == omitted["digest"]
            )
        ]
        with pytest.raises(rct.RenderError, match="left the manifest domain"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=v2
            )

    def test_duplicate_manifest_row_for_a_reserved_record_raises(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        reserved = v2["records"][0]
        row = next(
            r for r in manifest["records"]
            if r["family"] == reserved["code_type"]
            and r["n"] == reserved["n"]
            and r["canonical_digest"] == reserved["digest"]
        )
        manifest["records"].append(copy.deepcopy(row))
        with pytest.raises(rct.RenderError, match="manifest extension records repeat"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=v2
            )

    def test_a_repeated_reserved_record_raises(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        repeated = copy.deepcopy(v2)
        repeated["records"].append(copy.deepcopy(repeated["records"][0]))
        _recount(repeated)
        with pytest.raises(rct.RenderError, match="duplicate extension"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=repeated
            )

    @pytest.mark.parametrize("code_type,label", [
        ("css", "É"),
        ("css", "Q'"),
        ("pbb", "+1"),
        ("pbb", "01"),
    ])
    def test_malformed_reserved_label_raises(self, code_type, label):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        malformed = copy.deepcopy(v2)
        record = next(r for r in malformed["records"] if r["code_type"] == code_type)
        record["label"] = label
        with pytest.raises(rct.RenderError, match="unparseable|unprimed"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=malformed
            )

    def test_reserved_record_with_extra_field_raises(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        malformed = copy.deepcopy(v2)
        malformed["records"][0]["alias"] = malformed["records"][0]["label"]
        with pytest.raises(rct.RenderError, match="keys differ"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=malformed
            )

    def test_reserved_css_label_colliding_semantically_with_v1_raises(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        collision = copy.deepcopy(v2)
        css_record = next(r for r in collision["records"] if r["code_type"] == "css")
        v1_record = next(r for r in css_v1 if r["n"] == css_record["n"])
        css_record["label"] = v1_record["label"].rstrip("'")
        with pytest.raises(rct.RenderError, match="semantic label collision"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=collision
            )

    def test_two_reserved_records_with_same_semantic_label_raise(self):
        manifest, css_v1, pbb_v1, v2 = self._committed()
        collision = copy.deepcopy(v2)
        by_bucket = {}
        for record in collision["records"]:
            bucket = (record["code_type"], record["n"])
            if bucket in by_bucket:
                record["label"] = by_bucket[bucket]["label"]
                break
            by_bucket[bucket] = record
        else:  # pragma: no cover - the committed map has many repeated buckets
            pytest.fail("expected two committed extension records in one bucket")
        with pytest.raises(rct.RenderError, match="semantic label collision"):
            rct.expected_extension_records(
                manifest, css_v1, pbb_v1, reserved_map=collision
            )


class TestBuildLabelLookup:
    def test_extension_colliding_with_v1_digest_raises(self):
        css_v1 = [{"digest": "c1", "label": "A", "n": 144}]
        pbb_v1 = []
        ext = {"records": [{"code_type": "css", "digest": "c1", "label": "Z", "n": 144}]}
        with pytest.raises(rct.RenderError, match="collides with a frozen v1 digest"):
            rct._build_label_lookup(css_v1, pbb_v1, ext)

    def test_extension_reusing_a_v1_label_at_the_same_n_raises(self):
        pbb_v1 = [{"digest": "p1", "label": "48", "n": 36}]
        ext = {"records": [{"code_type": "pbb", "digest": "p2", "label": "48", "n": 36}]}
        with pytest.raises(rct.RenderError, match="names two digests"):
            rct._build_label_lookup([], pbb_v1, ext)

    def test_two_extension_digests_with_one_label_raise(self):
        ext = {"records": [
            {"code_type": "css", "digest": "c1", "label": "Z", "n": 288},
            {"code_type": "css", "digest": "c2", "label": "Z", "n": 288},
        ]}
        with pytest.raises(rct.RenderError, match="names two digests"):
            rct._build_label_lookup([], [], ext)

    def test_one_label_at_two_block_lengths_or_families_is_allowed(self):
        pbb_v1 = [{"digest": "p1", "label": "48", "n": 36}]
        ext = {"records": [
            {"code_type": "pbb", "digest": "p2", "label": "48", "n": 72},
            {"code_type": "css", "digest": "c1", "label": "48", "n": 36},
        ]}
        css_labels, pbb_labels = rct._build_label_lookup([], pbb_v1, ext)
        assert pbb_labels == {"p1": "48", "p2": "48"} and css_labels == {"c1": "48"}


# ---------------------------------------------------------------------------
# --freeze-extension-labels
# ---------------------------------------------------------------------------

class TestFreezeExtensionLabels:
    def test_refuses_to_overwrite_the_already_frozen_map(self):
        assert rct.EXTENSION_LABEL_MAP_V2_PATH.exists(), "expected the v2 map to already be frozen on this branch"
        with pytest.raises(rct.RenderError, match="immutable"):
            rct.freeze_extension_labels()

    def test_relabeling_a_frozen_v1_digest_raises(self, tmp_path, monkeypatch):
        manifest = {"records": [
            {"family": "css", "n": 72, "canonical_digest": "c1", "origin": "verified_extension"},
        ]}
        css_v1 = [{"n": 72, "digest": "c1", "label": "A"}]
        pbb_v1 = []
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        (tmp_path / "css_v1.json").write_text(json.dumps(css_v1))
        (tmp_path / "pbb_v1.json").write_text(json.dumps(pbb_v1))

        monkeypatch.setattr(rct, "MANIFEST_PATH", tmp_path / "manifest.json")
        monkeypatch.setattr(rct, "CSS_LABEL_MAP_V1_PATH", tmp_path / "css_v1.json")
        monkeypatch.setattr(rct, "PBB_LABEL_MAP_V1_PATH", tmp_path / "pbb_v1.json")
        monkeypatch.setattr(rct, "EXTENSION_LABEL_MAP_V2_PATH", tmp_path / "ext_v2.json")

        with pytest.raises(rct.RenderError, match="relabel a frozen CSS digest"):
            rct.freeze_extension_labels()

    def test_fresh_extension_labels_continue_after_v1_max_per_bucket(self, tmp_path, monkeypatch):
        manifest = {"records": [
            {"family": "css", "n": 72, "canonical_digest": "cA", "origin": "published_core"},
            {"family": "css", "n": 72, "canonical_digest": "cB", "origin": "verified_extension"},
            {"family": "pbb", "n": 36, "canonical_digest": "pA", "origin": "published_core"},
            {"family": "pbb", "n": 36, "canonical_digest": "pB", "origin": "verified_extension"},
        ]}
        css_v1 = [{"n": 72, "digest": "cA", "label": "A"}]
        pbb_v1 = [{"n": 36, "digest": "pA", "label": "3"}]
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        (tmp_path / "css_v1.json").write_text(json.dumps(css_v1))
        (tmp_path / "pbb_v1.json").write_text(json.dumps(pbb_v1))

        monkeypatch.setattr(rct, "MANIFEST_PATH", tmp_path / "manifest.json")
        monkeypatch.setattr(rct, "CSS_LABEL_MAP_V1_PATH", tmp_path / "css_v1.json")
        monkeypatch.setattr(rct, "PBB_LABEL_MAP_V1_PATH", tmp_path / "pbb_v1.json")
        monkeypatch.setattr(rct, "EXTENSION_LABEL_MAP_V2_PATH", tmp_path / "ext_v2.json")

        doc = rct.freeze_extension_labels()
        css_records = [r for r in doc["records"] if r["code_type"] == "css"]
        pbb_records = [r for r in doc["records"] if r["code_type"] == "pbb"]
        assert css_records == [{"code_type": "css", "n": 72, "digest": "cB", "label": "B"}]
        assert pbb_records == [{"code_type": "pbb", "n": 36, "digest": "pB", "label": "4"}]

        with pytest.raises(rct.RenderError, match="immutable"):
            rct.freeze_extension_labels()


# ---------------------------------------------------------------------------
# Full render join against the real committed artifacts (acceptance tests)
# ---------------------------------------------------------------------------

_RENDER_OUTPUT_NAMES = ("CSS_TEX_PATH", "PBB_TEX_PATH", "ALL_CODES_MD_PATH", "RENDER_INDEX_PATH")


class TestRenderFullJoin:
    """Real, non-mocked build against the committed manifest/connectivity/LC/
    label-map artifacts on this branch. These are the final-v2 (post-WS0,
    post-WS5-render) values.

    The render writes into a temporary directory, never into the tracked
    paper/ and results/ files, so running the suite leaves the tree clean.
    The committed outputs are compared against that render separately."""

    @pytest.fixture(scope="class")
    def committed_paths(self, tmp_path_factory):
        out_dir = tmp_path_factory.mktemp("render")
        real = {name: getattr(rct, name) for name in _RENDER_OUTPUT_NAMES}
        with pytest.MonkeyPatch.context() as mp:
            for name, path in real.items():
                mp.setattr(rct, name, out_dir / path.name)
            yield real

    @pytest.fixture(scope="class")
    def stats(self, committed_paths):
        return rct.render()

    def test_committed_render_index_equals_fresh_render(self, stats, committed_paths):
        fresh = rct.RENDER_INDEX_PATH.read_bytes()
        assert committed_paths["RENDER_INDEX_PATH"].read_bytes() == fresh

    @pytest.mark.paper_v2
    def test_committed_paper_tables_equal_fresh_render(self, stats, committed_paths):
        for name in ("CSS_TEX_PATH", "PBB_TEX_PATH", "ALL_CODES_MD_PATH"):
            assert committed_paths[name].read_bytes() == getattr(rct, name).read_bytes(), name

    def test_counts_match_manifest(self, stats):
        assert stats["css_classes"] == 122
        assert stats["pbb_classes"] == 1049
        assert stats["css_representations"] == 248

    def test_css_tex_digest_set_equals_manifest_css_digest_set(self, stats):
        manifest = rct._load_json(rct.MANIFEST_PATH)
        css_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "css"}
        render_index = rct._load_json(rct.RENDER_INDEX_PATH)
        rendered = {row["digest"] for rows in render_index["css_table"].values() for row in rows}
        assert rendered == css_digests

    def test_pbb_tex_digest_set_equals_manifest_pbb_digest_set(self, stats):
        manifest = rct._load_json(rct.MANIFEST_PATH)
        pbb_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "pbb"}
        render_index = rct._load_json(rct.RENDER_INDEX_PATH)
        rendered = {row["digest"] for rows in render_index["pbb_table"].values() for row in rows}
        assert rendered == pbb_digests

    def test_all_codes_md_covers_every_class_exactly_once(self, stats):
        manifest = rct._load_json(rct.MANIFEST_PATH)
        all_digests = {r["canonical_digest"] for r in manifest["records"]}
        text = rct.ALL_CODES_MD_PATH.read_text()
        found = {
            line.rsplit("`", 2)[1]
            for line in text.splitlines()
            if line.startswith("| ") and line.rstrip().endswith("|") and "`" in line
        }
        assert found == all_digests

    def test_144_54_4_ninefold_replica_row_matches_impact_report(self, stats):
        digest = "1a19dd4dbc6cfd3e953cc0ac273c361165fd9bf643fa8e9516d1f9cabd139ed9"
        render_index = rct._load_json(rct.RENDER_INDEX_PATH)
        rows = [row for row in render_index["css_table"]["144"] if row["digest"] == digest]
        assert len(rows) == 3  # 3 polynomial representations of this class
        tex = rct.CSS_TEX_PATH.read_text()
        assert "$=$[[16,6,2]]$^{\\oplus9}$" in tex

    def test_untrusted_dagger_applied_to_both_families(self, stats):
        manifest = rct._load_json(rct.MANIFEST_PATH)
        css_untrusted = sum(1 for r in manifest["records"] if r["family"] == "css" and r["untrusted"])
        pbb_untrusted = sum(1 for r in manifest["records"] if r["family"] == "pbb" and r["untrusted"])
        assert css_untrusted == 2
        # Only PARTIAL/UNTRUSTED trust levels are low-confidence; EXACT and
        # TRUSTED rows never get the dagger.
        assert pbb_untrusted == 7
        for r in manifest["records"]:
            if r["family"] == "pbb" and r["origin"] == "published_core":
                assert r["untrusted"] == (r["trust_level"] in ("PARTIAL", "UNTRUSTED"))
        css_tex = rct.CSS_TEX_PATH.read_text()
        pbb_tex = rct.PBB_TEX_PATH.read_text()
        assert css_tex.count("$^\\dagger$") >= css_untrusted
        assert pbb_tex.count("$^\\dagger$") >= pbb_untrusted

    def test_lc_tri_state_counts_match_lc_audit(self, stats):
        pbb_tex = rct.PBB_TEX_PATH.read_text()
        # one "CSS" LC-column token per proved_css row; counted via the render index
        render_index = rct._load_json(rct.RENDER_INDEX_PATH)
        conclusions = [
            row["lc_conclusion"] for rows in render_index["pbb_table"].values() for row in rows
        ]
        assert conclusions.count("proved_css") == 61
        assert conclusions.count("not_found_in_tested_families") == 988

    def test_rerender_is_byte_identical(self, stats):
        before = {
            path: path.read_bytes()
            for path in (rct.CSS_TEX_PATH, rct.PBB_TEX_PATH, rct.ALL_CODES_MD_PATH, rct.RENDER_INDEX_PATH)
        }
        rct.render()
        after = {path: path.read_bytes() for path in before}
        assert before == after

    def test_render_outputs_writes_nothing_and_equals_the_files(self, stats):
        before = {path: path.stat().st_mtime_ns for path in
                  (rct.CSS_TEX_PATH, rct.PBB_TEX_PATH, rct.ALL_CODES_MD_PATH, rct.RENDER_INDEX_PATH)}
        outputs, fresh_stats = rct.render_outputs()
        assert sorted(outputs) == sorted(before)
        assert {path: path.stat().st_mtime_ns for path in before} == before
        assert all(path.read_text() == text for path, text in outputs.items())
        assert fresh_stats == stats

    def test_missing_extension_map_fails_closed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(rct, "EXTENSION_LABEL_MAP_V2_PATH", tmp_path / "does_not_exist.json")
        with pytest.raises(rct.RenderError, match="freeze-extension-labels"):
            rct.render()

    def test_byte_changed_extension_map_fails_closed(self, monkeypatch, tmp_path):
        changed = tmp_path / "catalogue_extension_label_map_v2.json"
        changed.write_bytes(rct.EXTENSION_LABEL_MAP_V2_PATH.read_bytes() + b"\n")
        monkeypatch.setattr(rct, "EXTENSION_LABEL_MAP_V2_PATH", changed)
        with pytest.raises(rct.RenderError, match="byte hash differs"):
            rct.render_outputs()


class TestExtensionMapDomainCheck:
    """The v2 map is checked by (code_type, n, digest) domain, not manifest bytes."""

    def test_stale_manifest_byte_hash_with_same_domain_passes(self):
        # _valid_domain_fixture's source_hashes entry is deliberately stale.
        rct._check_domains(*_valid_domain_fixture())

    def test_n_mismatch_is_rejected(self):
        manifest, conn, lc, css_v1, pbb_v1, ext = _valid_domain_fixture()
        ext["records"][0]["n"] = 144
        with pytest.raises(rct.RenderError, match="new versioned map"):
            rct._check_domains(manifest, conn, lc, css_v1, pbb_v1, ext)

    def test_cohort_expansion_is_rejected(self):
        manifest, conn, lc, css_v1, pbb_v1, ext = _valid_domain_fixture()
        manifest["records"].append(
            {"family": "pbb", "origin": "verified_extension", "n": 36, "canonical_digest": "p3"}
        )
        conn["p3"] = {}
        lc["p3"] = {}
        with pytest.raises(rct.RenderError, match="missing=1"):
            rct._check_domains(manifest, conn, lc, css_v1, pbb_v1, ext)

    def test_duplicate_record_is_rejected(self):
        manifest, conn, lc, css_v1, pbb_v1, ext = _valid_domain_fixture()
        ext["records"].append(dict(ext["records"][1]))
        _recount(ext)
        with pytest.raises(rct.RenderError, match="duplicate"):
            rct._check_domains(manifest, conn, lc, css_v1, pbb_v1, ext)
