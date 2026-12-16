"""Tests for scripts/reconcile_publication_artifacts.py (WS5's final
reconciliation gate, plan Verification step 13)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "reconcile_publication_artifacts", REPO_ROOT / "scripts" / "reconcile_publication_artifacts.py"
)
rpa = importlib.util.module_from_spec(_spec)
sys.modules["reconcile_publication_artifacts"] = rpa
_spec.loader.exec_module(rpa)

ALL_CHECK_IDS = [
    "render_index_source_hashes_fresh",
    "manifest_connectivity_digest_sets_match",
    "lc_audit_covers_all_pbb_digests",
    "lc_summary_counts_match_rows",
    "core_pbb_lc_counts_match_paper_claim",
    "full_v2_lc_counts_match_paper_claim",
    "pareto_panels_match_filter_rules",
    "ler_replica_relabeling_matches_connectivity",
    "ler_figure_bound_to_code_identity",
    "extension_label_map_bijects_manifest",
    "render_index_covers_manifest_exactly_once",
    "render_index_row_values_match_sources",
    "rendered_catalogue_outputs_byte_identical",
    "figure_outputs_bound_to_indexes",
    "compiled_pdfs_contain_rendered_content",
    "committed_pdfs_equal_fresh_compile",
    "manuscript_impact_report_fresh",
    "tab_codes_footnotes_match_decomposability",
    "paper_tex_corrected_anchor_substrings_present",
    "paper_tex_unchanged_anchor_substrings_present",
    "supplemental_tex_corrected_anchor_substrings_present",
    "paper_tex_lc_counts_anchor_substrings_present",
    "campaign_scope_consistency",
    "theorem3_sufficient_only_and_lc_gaps_visible",
    "bliss_rowspace_terminology_absent",
]


class TestCheckHelper:
    def test_pass_status(self):
        result = rpa._check("x", "desc", True, {"a": 1})
        assert result == {"check_id": "x", "description": "desc", "status": "pass", "details": {"a": 1}}

    def test_fail_status(self):
        result = rpa._check("x", "desc", False, {})
        assert result["status"] == "fail"


class TestPaperCodeMacroArg:
    def test_simple_label_unchanged(self):
        assert rpa._paper_code_macro_arg("[[144,54,2]]") == "144,54,2"

    def test_leq_label_uses_leq_brace_group(self):
        # Regression: the rendered table wraps the upper-bound marker in its
        # own brace group ($\code{360,20,{\leq}14}$), not a bare "\leq 14".
        assert rpa._paper_code_macro_arg("[[360,20,<=14]]") == "360,20,{\\leq}14"


class TestTableRowPatternNestedBraces:
    """Regression for the bug this script's first run caught: [^}]+ stops
    at the inner brace of {\\leq}, silently dropping both <=14 rows from
    the footnote scan. Non-greedy .+? must still find the true close."""

    def test_matches_label_with_nested_leq_brace_group(self):
        table_text = (
            r"$\code{360,20,{\leq}14}$$^{\P\otimes}$ & $(30,6)$ & foo & bar & "
            r"$\leq 14$ & $\leq 10.9$ & 14 & $1\times$ & MX \\"
        )
        matches = list(rpa._TABLE_ROW_PATTERN.finditer(table_text))
        assert len(matches) == 1
        macro_arg, trailing = matches[0].groups()
        assert macro_arg == "360,20,{\\leq}14"
        assert "otimes" in trailing

    def test_matches_simple_label_without_nested_braces(self):
        table_text = r"$\code{144,54,2}$$^{\P\otimes}$ & $(12,6)$ & foo & bar \\"
        matches = list(rpa._TABLE_ROW_PATTERN.finditer(table_text))
        assert len(matches) == 1
        assert matches[0].group(1) == "144,54,2"

    def test_non_decomposable_row_has_no_otimes_in_trailing(self):
        table_text = r"$\code{288,16,12}$ & $(12,12)$ & foo & bar \\"
        matches = list(rpa._TABLE_ROW_PATTERN.finditer(table_text))
        assert len(matches) == 1
        assert "otimes" not in matches[0].group(2)


class TestExtractHelpers:
    def test_extract_tab_codes_table_text_starts_after_label(self):
        text = "before\\label{tab:codes}\nignored\\begin{tabular}{lc}\nROWTEXT\\end{tabular}\nafter"
        table_text = rpa._extract_tab_codes_table_text(text)
        assert table_text.startswith("\\begin{tabular}")
        assert "ROWTEXT" in table_text
        assert "after" not in table_text

    def test_extract_app_lc_text_stops_before_connectivity_section(self):
        text = (
            "prelude\\label{app:lc}\nLC BODY\n"
            "\\section{Connectivity and decomposability audit}\nCONN BODY"
        )
        app_lc_text = rpa._extract_app_lc_text(text)
        assert "LC BODY" in app_lc_text
        assert "CONN BODY" not in app_lc_text


class TestExtensionLabelMapBijection:
    """Regression: PBB extension labels are decimal integers scoped per
    block length n (e.g. '48' legitimately appears once at n=36 and once at
    n=72), not a single global namespace."""

    NO_V1 = {"css": [], "pbb": []}
    # v1 labels 1..47 at n=36 and n=72 end in 47, so the next minted label is 48.
    V1_TO_47 = {"css": [], "pbb": [{"digest": f"v{n}_{i}", "n": n, "label": str(i)}
                                   for n in (36, 72) for i in range(1, 48)]}

    def _manifest(self, digests, n=36):
        return {"records": [{"canonical_digest": d, "family": "pbb", "origin": "verified_extension", "n": n}
                            for d in digests]}

    @staticmethod
    def _map(records):
        """An extension map with the metadata the freeze writes."""
        committed = rpa.load_json(rpa.REPO_ROOT / "results" / "catalogue_extension_label_map_v2.json")
        counts = {family: sum(r["code_type"] == family for r in records) for family in ("css", "pbb")}
        return {**{k: v for k, v in committed.items() if k != "records"}, "counts": counts, "records": records}

    def test_same_label_reused_across_distinct_n_is_not_a_duplicate(self):
        manifest = {"records": self._manifest(["dA"], 36)["records"] + self._manifest(["dB"], 72)["records"]}
        extension_map = self._map([
            {"code_type": "pbb", "digest": "dA", "label": "48", "n": 36},
            {"code_type": "pbb", "digest": "dB", "label": "48", "n": 72},
        ])
        result = rpa.check_extension_label_map_bijects_manifest(manifest, extension_map, self.V1_TO_47)
        assert result["status"] == "pass"

    def test_swapped_labels_fail_although_the_bijection_holds(self):
        manifest = self._manifest(["dA", "dB"])
        extension_map = self._map([
            {"code_type": "pbb", "digest": "dA", "label": "2", "n": 36},
            {"code_type": "pbb", "digest": "dB", "label": "1", "n": 36},
        ])
        result = rpa.check_extension_label_map_bijects_manifest(manifest, extension_map, self.NO_V1)
        assert result["status"] == "fail"
        assert result["details"]["mismatches"] == {}
        assert result["details"]["records_equal_minting_rules"] is False
        assert result["details"]["records_differing_from_minting_rules"] == [
            "pbb:36:dA:1", "pbb:36:dA:2", "pbb:36:dB:1", "pbb:36:dB:2",
        ]

    def test_minted_labels_pass(self):
        manifest = self._manifest(["dA", "dB"])
        extension_map = self._map([
            {"code_type": "pbb", "digest": "dA", "label": "1", "n": 36},
            {"code_type": "pbb", "digest": "dB", "label": "2", "n": 36},
        ])
        assert rpa.check_extension_label_map_bijects_manifest(manifest, extension_map, self.NO_V1)["status"] == "pass"

    def test_same_label_reused_within_same_n_is_a_duplicate(self):
        manifest = self._manifest(["dA", "dB"])
        extension_map = self._map([
            {"code_type": "pbb", "digest": "dA", "label": "48", "n": 36},
            {"code_type": "pbb", "digest": "dB", "label": "48", "n": 36},
        ])
        result = rpa.check_extension_label_map_bijects_manifest(manifest, extension_map, self.NO_V1)
        assert result["status"] == "fail"
        assert result["details"]["mismatches"]["pbb"]["duplicate_labels"]

    def test_extension_label_reusing_a_v1_label_at_the_same_n_is_a_duplicate(self):
        manifest = self._manifest(["dA"])
        extension_map = self._map([{"code_type": "pbb", "digest": "dA", "label": "48", "n": 36}])
        v1 = {"css": [], "pbb": [{"digest": "v1", "label": "48", "n": 36}]}
        result = rpa.check_extension_label_map_bijects_manifest(manifest, extension_map, v1)
        assert result["status"] == "fail"
        assert result["details"]["mismatches"]["pbb"]["duplicate_labels"] == [
            {"n": 36, "label": "48", "digests": ["dA", "v1"]}
        ]

    def test_extension_digest_that_is_a_v1_digest_is_flagged(self):
        manifest = self._manifest(["v1"])
        extension_map = self._map([{"code_type": "pbb", "digest": "v1", "label": "9", "n": 72}])
        v1 = {"css": [], "pbb": [{"digest": "v1", "label": "48", "n": 36}]}
        result = rpa.check_extension_label_map_bijects_manifest(manifest, extension_map, v1)
        assert result["details"]["mismatches"]["pbb"]["extension_digests_in_v1"] == ["v1"]

    def test_duplicate_extension_record_is_flagged(self):
        manifest = self._manifest(["dA"])
        record = {"code_type": "pbb", "digest": "dA", "label": "48", "n": 36}
        result = rpa.check_extension_label_map_bijects_manifest(manifest, self._map([record, record]), self.NO_V1)
        assert result["details"]["mismatches"]["pbb"]["duplicate_extension_records"] == ["dA"]

    def test_committed_maps_pass(self):
        manifest = rpa.mir.load_manifest()
        result = rpa.check_extension_label_map_bijects_manifest(manifest, rpa.load_json(rpa.EXTENSION_LABEL_MAP_PATH))
        assert result["status"] == "pass"

    @pytest.mark.parametrize("field,value", [
        ("schema_version", "bogus"),
        ("pbb_encoder_version", "bogus"),
        ("counts", {"css": 0, "pbb": 0}),
    ])
    def test_committed_map_with_bogus_metadata_fails(self, field, value):
        manifest = rpa.mir.load_manifest()
        extension_map = {**rpa.load_json(rpa.EXTENSION_LABEL_MAP_PATH), field: value}
        result = rpa.check_extension_label_map_bijects_manifest(manifest, extension_map)
        assert result["status"] == "fail"
        assert any(field in p for p in result["details"]["metadata_problems"])

    def test_committed_map_with_a_wrong_v1_hash_fails(self):
        manifest = rpa.mir.load_manifest()
        extension_map = rpa.load_json(rpa.EXTENSION_LABEL_MAP_PATH)
        extension_map["source_hashes"]["css_label_map_v1.json"] = "0" * 64
        result = rpa.check_extension_label_map_bijects_manifest(manifest, extension_map)
        assert result["status"] == "fail"
        assert result["details"]["metadata_problems"] == [
            "extension map source_hashes css_label_map_v1.json differs from the v1 map on disk"
        ]


class TestRenderIndexCoversManifestOnce:
    """Regression: CSS classes may have several BLISS-distinct polynomial
    representations (multiple rows, same digest, distinct fingerprints);
    only PBB rows are required to be one-per-digest."""

    def test_css_class_with_multiple_representations_is_not_flagged(self):
        manifest = {"records": [{"canonical_digest": "c1", "family": "css"}]}
        render_index = {
            "css_table": {
                "288": [
                    {"digest": "c1", "representation_fingerprint": "fp1"},
                    {"digest": "c1", "representation_fingerprint": "fp2"},
                ]
            },
            "pbb_table": {},
        }
        result = rpa.check_render_index_covers_manifest_once(manifest, render_index)
        assert result["status"] == "pass"

    def test_duplicate_pbb_digest_is_flagged(self):
        manifest = {"records": [{"canonical_digest": "p1", "family": "pbb"}]}
        render_index = {"css_table": {}, "pbb_table": {"36": [{"digest": "p1"}, {"digest": "p1"}]}}
        result = rpa.check_render_index_covers_manifest_once(manifest, render_index)
        assert result["status"] == "fail"
        assert result["details"]["duplicate_pbb_digests"] == ["p1"]

    def test_duplicate_css_fingerprint_is_flagged(self):
        manifest = {"records": [{"canonical_digest": "c1", "family": "css"}]}
        render_index = {
            "css_table": {"288": [{"digest": "c1", "representation_fingerprint": "fp1"}, {"digest": "c1", "representation_fingerprint": "fp1"}]},
            "pbb_table": {},
        }
        result = rpa.check_render_index_covers_manifest_once(manifest, render_index)
        assert result["status"] == "fail"
        assert result["details"]["duplicate_css_fingerprints"] == ["fp1"]


@pytest.fixture(scope="module")
def committed():
    """The committed final-mode artifacts the content checks compare."""
    extension_map = rpa.load_json(rpa.EXTENSION_LABEL_MAP_PATH)
    lc_rows = rpa.load_jsonl(rpa.LC_ROWS_PATH)
    return {
        "manifest": rpa.mir.load_manifest(),
        "conn": rpa.mir.load_connectivity(),
        "lc": {r["canonical_digest"]: r for r in lc_rows},
        "labels": rpa.load_label_lookup(extension_map),
        "pareto": rpa.load_json(rpa.PARETO_INDEX_PATH),
        "ler": rpa.load_json(rpa.LER_FIGURE_INDEX_PATH),
        "render": rpa.load_json(rpa.RENDER_INDEX_PATH),
    }


@pytest.fixture(scope="module")
def fresh_figures():
    """One fresh render of both figures (about 1 s)."""
    return rpa.fresh_figure_renders()


def _copy(value):
    return json.loads(json.dumps(value))


class TestParetoContent:
    """P2-a: the Pareto check compares each point's content, not only the
    panel digest sets."""

    def test_committed_index_has_no_content_problems(self, committed):
        assert rpa.pareto_point_content_problems(committed["manifest"], committed["pareto"]) == []

    def _first(self, pareto, panel, **match):
        return next(p for p in pareto["points"] if p["panel"] == panel and all(p[k] == v for k, v in match.items()))

    def test_altered_distance_is_flagged(self, committed):
        pareto = _copy(committed["pareto"])
        self._first(pareto, "kd_pbb")["d"] += 1
        fields = {p["field"] for p in rpa.pareto_point_content_problems(committed["manifest"], pareto)}
        assert "d" in fields

    def test_relabelled_evidence_tier_is_flagged(self, committed):
        pareto = _copy(committed["pareto"])
        self._first(pareto, "fom_pbb", evidence_tier="upper_bound")["evidence_tier"] = "exact"
        fields = {p["field"] for p in rpa.pareto_point_content_problems(committed["manifest"], pareto)}
        assert "evidence_tier" in fields

    def test_flipped_frontier_flag_is_flagged(self, committed):
        pareto = _copy(committed["pareto"])
        point = self._first(pareto, "kd_css", in_frontier=True)
        point["in_frontier"] = False
        problems = rpa.pareto_point_content_problems(committed["manifest"], pareto)
        assert any(p["field"] == "in_frontier" and p["digest"] == point["digest"] for p in problems)

    def test_ceiling_marked_certified_is_flagged(self, committed):
        pareto = _copy(committed["pareto"])
        self._first(pareto, "fom_pbb", evidence_tier="upper_bound")["d_min_status"] = "certified"
        fields = {p["field"] for p in rpa.pareto_point_content_problems(committed["manifest"], pareto)}
        assert "d_min_status" in fields

    def test_recolored_point_is_flagged(self, committed):
        pareto = _copy(committed["pareto"])
        self._first(pareto, "kd_css")["color"] = "#000000"
        fields = {p["field"] for p in rpa.pareto_point_content_problems(committed["manifest"], pareto)}
        assert "color" in fields

    def test_wrong_structural_family_is_flagged(self, committed):
        pareto = _copy(committed["pareto"])
        point = self._first(pareto, "kd_css")
        point["structural_family"] = "other" if point["structural_family"] != "other" else "mixed"
        fields = {p["field"] for p in rpa.pareto_point_content_problems(committed["manifest"], pareto)}
        assert "structural_family" in fields

    def test_pbb_point_with_a_family_is_flagged(self, committed):
        pareto = _copy(committed["pareto"])
        self._first(pareto, "kd_pbb")["structural_family"] = "mixed"
        fields = {p["field"] for p in rpa.pareto_point_content_problems(committed["manifest"], pareto)}
        assert "structural_family" in fields

    @pytest.mark.paper_v2
    def test_reconcile_classifier_agrees_with_the_figure_script(self, committed):
        spec = importlib.util.spec_from_file_location(
            "_ppf_for_reconcile_test", REPO_ROOT / "paper" / "2606.02418" / "figures" / "plot_pareto_frontier.py"
        )
        ppf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ppf)
        assert ppf.CSS_FAMILY_COLOR == rpa.CSS_FAMILY_COLORS and ppf.PBB_COLOR == rpa.PBB_POINT_COLOR
        cases = [([(0, 0)], [(1, 0)]), ([(0, 0), (1, 1)], [(1, 0)]), ([(1, 0), (0, 2)], [(0, 1), (3, 0)]),
                 ([(1, 0), (2, 0)], [(0, 1)]), ([(1, 0), (0, 1)], [(2, 0)])]
        for record in committed["manifest"]["records"]:
            if record["family"] == "css":
                for rep in record["representations"]:
                    cases.append((rep["A_terms"], rep["B_terms"]))
        for A, B in cases:
            assert rpa._css_structural_family(A, B) == ppf.classify_structure(A, B), (A, B)

    def test_empty_panel_fails_the_check(self, committed):
        pareto = _copy(committed["pareto"])
        pareto["points"] = [p for p in pareto["points"] if p["panel"] != "fom_css"]
        result = rpa.check_pareto_panels_match_filter_rules(committed["manifest"], committed["conn"], pareto)
        assert result["status"] == "fail"
        assert result["details"]["mismatches"]["fom_css"]["empty_panel"] is True


class TestLerContent:
    def test_committed_index_has_no_content_problems(self, committed):
        assert rpa.ler_curve_content_problems(committed["manifest"], committed["conn"], committed["ler"]) == []

    def test_empty_curve_list_fails(self, committed):
        result = rpa.check_ler_replica_relabeling_matches_connectivity(committed["manifest"], committed["conn"], {"curves": []})
        assert result["status"] == "fail"

    def test_altered_label_is_flagged(self, committed):
        ler = _copy(committed["ler"])
        ler["curves"][0]["displayed_label"] = "[[144,12,14]]"
        reasons = {p["reason"] for p in rpa.ler_curve_content_problems(committed["manifest"], committed["conn"], ler)}
        assert "displayed_label mismatch" in reasons

    def test_altered_replica_multiplicity_is_flagged(self, committed):
        ler = _copy(committed["ler"])
        curve = next(c for c in ler["curves"] if c["is_relabeled_replica"])
        curve["replica_multiplicity"] = 3
        problems = rpa.ler_curve_content_problems(committed["manifest"], committed["conn"], ler)
        assert any(p["curve_id"] == curve["curve_id"] for p in problems)

    def test_dropped_sample_is_flagged(self, committed):
        ler = _copy(committed["ler"])
        ler["curves"][0]["sample_keys"] = ler["curves"][0]["sample_keys"][1:]
        reasons = {p["reason"] for p in rpa.ler_curve_content_problems(committed["manifest"], committed["conn"], ler)}
        assert "sample_keys != the source row's nonzero-LER samples" in reasons

    def test_reported_distance_has_no_ler_label_rule(self, committed):
        manifest = _copy(committed["manifest"])
        digest = committed["ler"]["curves"][0]["manifest_digest"]
        next(r for r in manifest["records"] if r["canonical_digest"] == digest)["distance_certainty"] = "reported"
        reasons = {p["reason"] for p in rpa.ler_curve_content_problems(manifest, committed["conn"], committed["ler"])}
        assert "no LER label rule for distance_certainty" in reasons


class TestLerIdentityBinding:
    """The figure's curves must be the identity file's raw curves, and the
    identity file must equal a fresh rebuild."""

    @pytest.fixture(scope="class")
    def identity(self):
        return rpa.load_json(REPO_ROOT / rpa.LER_IDENTITY_FILE)

    def _problems(self, committed, identity, ler=None, fresh=None):
        return rpa.ler_identity_problems(ler or committed["ler"], identity, identity if fresh is None else fresh)

    def test_committed_index_is_bound(self, committed, identity):
        assert self._problems(committed, identity) == []

    def test_identity_file_equals_a_fresh_rebuild(self, identity):
        import build_ler_code_identity

        assert build_ler_code_identity.build_identity()[0] == identity

    def test_stale_identity_file_is_flagged(self, committed, identity):
        fresh = _copy(identity)
        next(iter(fresh["raw_curves"].values()))["noise_model"] = "depolarizing_v2"
        reasons = {p.get("reason") for p in self._problems(committed, identity, fresh=fresh)}
        assert "ler_code_identity.json differs from a fresh rebuild" in reasons

    def test_failed_rebuild_is_flagged(self, committed, identity):
        problems = rpa.ler_identity_problems(committed["ler"], identity, None)
        assert {"reason": "fresh identity rebuild had join errors"} in problems

    def test_curve_with_a_different_source_row_is_flagged(self, committed, identity):
        ler = _copy(committed["ler"])
        ler["curves"][0]["source_row_index"] += 1
        assert any(p.get("field") == "source_row_index" for p in self._problems(committed, identity, ler=ler))

    def test_unknown_curve_id_is_flagged(self, committed, identity):
        ler = _copy(committed["ler"])
        ler["curves"][0]["curve_id"] = "threshold_simulation_milp:99"
        reasons = {p.get("reason") for p in self._problems(committed, identity, ler=ler)}
        assert "curve_id not in the identity file" in reasons

    def test_replica_multiplicity_differing_from_the_derived_curve_is_flagged(self, committed, identity):
        ler = _copy(committed["ler"])
        curve = next(c for c in ler["curves"] if c["is_relabeled_replica"])
        curve["replica_multiplicity"] += 1
        reasons = {p.get("reason") for p in self._problems(committed, identity, ler=ler)}
        assert "replica does not match its derived base curve" in reasons

    def test_wrong_identity_file_name_is_flagged(self, committed, identity):
        ler = _copy(committed["ler"])
        ler["source_identity_file"] = "results/other.json"
        reasons = {p.get("reason") for p in self._problems(committed, identity, ler=ler)}
        assert "figure index does not name the identity file" in reasons


class TestRenderRowContent:
    def _problems(self, committed, render):
        return rpa.render_row_content_problems(
            committed["manifest"], committed["conn"], committed["lc"], committed["labels"], render
        )

    def test_committed_index_has_no_content_problems(self, committed):
        assert self._problems(committed, committed["render"]) == []

    def _first_row(self, render, table):
        return next(row for bucket in render[table].values() for row in bucket)

    def test_altered_distance_text_is_flagged(self, committed):
        render = _copy(committed["render"])
        row = self._first_row(render, "pbb_table")
        row["distance_value_text"] = "99"
        assert any(p.get("field") == "distance_value_text" for p in self._problems(committed, render))

    def test_flipped_connectivity_is_flagged(self, committed):
        render = _copy(committed["render"])
        row = self._first_row(render, "css_table")
        row["is_connected"] = not row["is_connected"]
        assert any(p.get("field") == "is_connected" for p in self._problems(committed, render))

    def test_altered_lc_conclusion_is_flagged(self, committed):
        render = _copy(committed["render"])
        row = self._first_row(render, "pbb_table")
        row["lc_conclusion"] = "proved_css" if row["lc_conclusion"] != "proved_css" else "not_found_in_tested_families"
        assert any(p.get("field") == "lc_conclusion" for p in self._problems(committed, render))

    def test_altered_label_is_flagged(self, committed):
        render = _copy(committed["render"])
        self._first_row(render, "pbb_table")["label"] = "999999"
        assert any(p.get("field") == "label" for p in self._problems(committed, render))

    def test_dropped_css_representation_row_is_flagged(self, committed):
        render = _copy(committed["render"])
        bucket = next(b for b in render["css_table"].values() if b)
        bucket.pop(0)
        reasons = {p.get("reason") for p in self._problems(committed, render)}
        assert "row count != representation count" in reasons

    def test_empty_table_is_flagged(self, committed):
        render = _copy(committed["render"])
        render["pbb_table"] = {}
        reasons = {p.get("reason") for p in self._problems(committed, render)}
        assert "table has no rows" in reasons

    def test_altered_representation_fingerprint_is_flagged(self, committed):
        render = _copy(committed["render"])
        self._first_row(render, "css_table")["representation_fingerprint"] = "0" * 16
        assert self._problems(committed, render) != []

    def test_fingerprint_rule_matches_the_renderer(self, committed):
        import render_catalogue_tables

        for record in committed["manifest"]["records"]:
            if record["family"] == "css":
                for rep in record["representations"]:
                    assert rpa._representation_fingerprint(rep) == render_catalogue_tables._representation_fingerprint(rep)


class TestRenderedAndCompiledOutputs:
    """P2-8: rendered files equal an in-memory render, figure files are bound
    to their indexes by sha256, and the compiled PDFs show the rendered text."""

    def test_stale_rendered_file_is_flagged(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rpa, "REPO_ROOT", tmp_path)
        (tmp_path / "a.tex").write_text("old")
        (tmp_path / "b.md").write_text("same")
        result = rpa.check_rendered_catalogue_outputs_byte_identical({tmp_path / "a.tex": "new", tmp_path / "b.md": "same"})
        assert result["status"] == "fail" and result["details"]["stale"] == ["a.tex"]

    def test_ler_label_probe_drops_math_glyphs(self):
        assert rpa.ler_label_probe(r"[[360,20,$\leq$14]] $=$ [[180,10,$\leq$14]]$^{\oplus2}$") == "[[360,20,14]]=[[180,10,14]]2"
        assert rpa.ler_label_probe("PBB [[72,4,8]]") == "PBB[[72,4,8]]"

    @pytest.mark.paper_v2
    def test_figure_hash_mismatch_and_missing_label_are_flagged(self, committed, fresh_figures):
        pareto, ler = _copy(committed["pareto"]), _copy(committed["ler"])
        pareto["output_sha256"][rpa.FIGURE_OUTPUTS["pareto"][0]] = "0" * 64
        text = "".join(rpa.ler_label_probe(c["displayed_label"]) for c in ler["curves"][:-1])
        problems = rpa.figure_output_problems(pareto, ler, text, fresh_figures)
        assert any(p.get("reason") == "file sha256 differs from the figure index" for p in problems)
        assert [p["curve_id"] for p in problems if "curve_id" in p] == [ler["curves"][-1]["curve_id"]]

    def test_missing_pdf_text_and_fresh_render_fail_closed(self, committed):
        problems = rpa.figure_output_problems(committed["pareto"], committed["ler"], None, None)
        assert {"figure": "ler", "reason": "pdftotext or the LER PDF is missing"} in problems
        assert {p["figure"] for p in problems if p["reason"] == "fresh render failed or is missing"} == {"pareto", "ler"}
        details = rpa.compiled_pdf_problems(None, None, None, {"css": [], "pbb": []})
        assert rpa.check_compiled_pdfs_contain_rendered_content(details)["status"] == "fail"

    @pytest.mark.paper_v2
    def test_fresh_render_leaves_global_rcparams_unchanged(self, fresh_figures):
        import matplotlib.pyplot as plt

        assert "error" not in fresh_figures["ler"]
        assert plt.rcParams["axes.spines.top"] is True and plt.rcParams["axes.spines.right"] is True

    @pytest.mark.paper_v2
    def test_fresh_render_error_fails_closed(self, committed, fresh_figures):
        fresh = {**fresh_figures, "pareto": {"error": "RuntimeError: boom"}}
        text = "".join(rpa.ler_label_probe(c["displayed_label"]) for c in committed["ler"]["curves"])
        problems = rpa.figure_output_problems(committed["pareto"], committed["ler"], text, fresh)
        assert problems == [{"figure": "pareto", "reason": "fresh render failed or is missing", "error": "RuntimeError: boom"}]

    @pytest.mark.paper_v2
    def test_removed_curve_differs_from_the_fresh_render(self, committed, fresh_figures):
        ler = _copy(committed["ler"])
        ler["curves"].pop(3)
        text = "".join(rpa.ler_label_probe(c["displayed_label"]) for c in ler["curves"])
        problems = rpa.figure_output_problems(committed["pareto"], ler, text, fresh_figures)
        assert problems == [{"figure": "ler", "reason": "figure index differs from a fresh render", "differing_keys": ["curves"]}]

    @pytest.mark.paper_v2
    def test_reordered_points_differ_from_the_fresh_render(self, committed, fresh_figures):
        pareto = _copy(committed["pareto"])
        pareto["points"][0], pareto["points"][1] = pareto["points"][1], pareto["points"][0]
        text = "".join(rpa.ler_label_probe(c["displayed_label"]) for c in committed["ler"]["curves"])
        problems = rpa.figure_output_problems(pareto, committed["ler"], text, fresh_figures)
        assert [p["reason"] for p in problems] == ["figure index differs from a fresh render"]

    @pytest.mark.paper_v2
    def test_changed_figure_with_updated_hashes_differs_from_the_fresh_render(
        self, committed, fresh_figures, tmp_path, monkeypatch,
    ):
        # The file and its index hash change together, so the sha256 binding
        # holds; only the fresh render catches it.
        monkeypatch.setattr(rpa, "REPO_ROOT", tmp_path)
        for rels in rpa.FIGURE_OUTPUTS.values():
            for rel in rels:
                (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / rel).write_bytes((REPO_ROOT / rel).read_bytes())
        png = rpa.FIGURE_OUTPUTS["pareto"][1]
        (tmp_path / png).write_bytes((tmp_path / png).read_bytes() + b"\0")
        pareto = _copy(committed["pareto"])
        pareto["output_sha256"][png] = rpa._sha256_file(tmp_path / png)
        text = "".join(rpa.ler_label_probe(c["displayed_label"]) for c in committed["ler"]["curves"])
        problems = rpa.figure_output_problems(pareto, committed["ler"], text, fresh_figures)
        assert problems == [
            {"figure": "pareto", "reason": "figure index differs from a fresh render", "differing_keys": ["output_sha256"]},
            {"figure": "pareto", "path": png, "reason": "file differs from a fresh render"},
        ]

    def test_tex_table_rows_reads_every_cell_in_column_order(self):
        tex = (
            "Cl. & $(\\ell,m)$ & $A(x,y)$ & $k$ & $d$ & $\\FOM$ & Conn. & LC \\\\\n"
            "\\multicolumn{8}{l}{continued}\\\\\n"
            "J & $(6,12)$ & $1{+}x$ & 12 & $\\leq 14$ & $\\leq 10.9$ & conn. & CSS \\\\\n"
        )
        assert rpa.tex_table_rows(tex) == [
            {"label": "J", "ell_m": "$(6,12)$",
             "cells": ["$1{+}x$", "12", "$\\leq 14$", "$\\leq 10.9$", "conn.", "CSS"]}
        ]

    def test_tex_table_row_with_a_wrong_cell_count_raises(self):
        tex = "Cl. & $(\\ell,m)$ & $k$ \\\\\nJ & $(6,12)$ & 12 & 13 \\\\\n"
        with pytest.raises(ValueError, match="row has 4 cells, header has 3"):
            rpa.tex_table_rows(tex)

    def test_cell_probe_keeps_marker_glyphs(self):
        assert rpa.cell_probe("$\\leq 14$$^\\dagger$") == "≤14†"
        assert rpa.cell_probe("6$^{*}$") == "6∗"
        assert rpa.cell_probe("$=$[[180,4,$\\leq$16]]$^{\\oplus2}$") == "=[[180,4,≤16]]⊕2"
        assert rpa.cell_probe("$1{+}x^{2}y^{3}$") == "1+x2y3"
        assert rpa.cell_probe("--") == "–"

    def _rows(self):
        return [
            {"label": "J", "ell_m": "$(6,12)$",
             "cells": ["$1{+}xy^{3}$", "$y{+}x^{2}$", "12", "12", "12.0", "conn.", "--"]},
            {"label": "K", "ell_m": "$(12,6)$",
             "cells": ["$x{+}y$", "$1{+}y^{2}$", "8", "$\\leq 14$$^\\dagger$", "$\\leq 10.9$",
                       "$=$[[72,4,8]]$^{\\oplus2}$", "CSS"]},
        ]

    def _table(self, rows=None):
        return {
            "header": ["Cl.", "$(\\ell,m)$", "$A$", "$B$", "$k$", "$d$", "$\\FOM$", "Conn.", "LC"],
            "rows": self._rows() if rows is None else rows,
        }

    PDF_ROWS = (
        "TABLE I: The first caption.\n"
        "Cl. (l,m) A B k d FOM Conn. LC\n"
        "J (6, 12) 1 + xy3 y + x2 12 12 12.0 conn. –\n"
        "K (12, 6) x + y 1 + y2 8 ≤ 14† ≤ 10.9 = [[72,4,8]]⊕2 CSS\n"
        "TABLE II: The next caption."
    )

    def _problems(self, text, tables=None):
        return rpa.table_row_probe_problems(rpa.pdf_cell_text(text), tables or [self._table()])[0]

    def test_table_rows_found_in_order_pass(self):
        assert self._problems(self.PDF_ROWS) == []

    def test_tex_tables_splits_each_longtable(self):
        header = "Cl. & $(\\ell,m)$ & $k$ \\\\\n"
        tex = ("\\begin{longtable*}{ll}\n" + header + "J & $(6,12)$ & 12 \\\\\n\\end{longtable*}\n"
               "\\begin{longtable*}{ll}\n" + header + "K & $(12,6)$ & 8 \\\\\n\\end{longtable*}\n")
        assert [[r["label"] for r in rows] for rows in rpa.tex_tables(tex)] == [["J"], ["K"]]

    @pytest.mark.parametrize("old, new, column", [
        ("1 + y2 8", "1 + y3 8", 3),              # polynomial B
        ("8 ≤ 14†", "8 ≤ 16†", 5),                 # distance
        ("≤ 14† ≤", "≤ 14∗ ≤", 5),                 # marker glyph
        ("= [[72,4,8]]⊕2", "conn.", 7),           # Conn.
        ("⊕2 CSS", "⊕2 XXXX", 8),                 # LC of the last row
        ("⊕2 CSS", "⊕2 –", 8),                    # LC
        ("y2 8 ≤", "y2 80 ≤", 5),                 # "8" is only a prefix of "80"
    ])
    def test_wrong_cell_in_row_k_is_flagged(self, old, new, column):
        assert old in self.PDF_ROWS
        problems = self._problems(self.PDF_ROWS.replace(old, new))
        assert [(p["label"], p["column"]) for p in problems] == [("K", column)]

    def test_a_cell_that_is_a_prefix_at_the_row_end_is_flagged(self):
        problems = self._problems(self.PDF_ROWS.replace("⊕2 CSS", "⊕2 CSSX"))
        assert [(p["label"], p["reason"]) for p in problems] == [("K", "row does not end at a word boundary")]

    def test_a_missing_word_boundary_is_flagged(self):
        problems = self._problems(self.PDF_ROWS.replace("conn. –", "conn.–"))
        assert [(p["label"], p["column"]) for p in problems] == [("J", 8)]

    def test_cells_out_of_column_order_are_flagged(self):
        problems = self._problems(self.PDF_ROWS.replace("12 12 12.0", "12.0 12 12"))
        assert [(p["label"], p["column"]) for p in problems] == [("J", 5)]

    def test_rows_out_of_order_are_flagged(self):
        caption, header, j, k, next_caption = self.PDF_ROWS.split("\n")
        problems = self._problems("\n".join([caption, header, k, j, next_caption]))
        assert [p["label"] for p in problems] == ["J"]

    def test_text_between_rows_is_flagged(self):
        caption, header, j, k, next_caption = self.PDF_ROWS.split("\n")
        problems = self._problems("\n".join([caption, header, j, "an old row", k, next_caption]))
        assert [(p["label"], p["column"]) for p in problems] == [("K", 0)]

    def test_extra_text_after_the_last_row_is_flagged(self):
        problems = self._problems(self.PDF_ROWS.replace("CSS\n", "CSS\nan old row\n"))
        assert [p["reason"] for p in problems] == ["the last row is not followed by a caption or section heading"]

    def test_a_page_break_inside_a_table_passes(self):
        caption, header, j, k, next_caption = self.PDF_ROWS.split("\n")
        page_break = "\f3\nTable I (continued)\nCl. (ℓ,m) A(x,y) B(x,y) k d FOM Conn. LC\n"
        assert self._problems("\n".join([caption, header, j]) + "\n" + page_break + k + "\n" + next_caption) == []

    def test_each_table_is_found_after_the_previous_one(self):
        _, header, j, k, _ = self.PDF_ROWS.split("\n")
        rows = self._rows()
        text = "\n".join(["TABLE I: caption", header, j, "TABLE II: caption", header, k, "II. NEXT SECTION"])
        tables = [self._table(rows[:1]), self._table(rows[1:])]
        assert self._problems(text, tables) == []
        problems = self._problems(text, list(reversed(tables)))
        assert [(p["table"], p["reason"]) for p in problems] == [
            (1, "first row label and (ell,m) not found after the previous table"),
        ]

    def test_text_between_header_and_first_row_is_flagged(self):
        caption, header, j, k, next_caption = self.PDF_ROWS.split("\n")
        problems = self._problems("\n".join([caption, header, "an old row", j, k, next_caption]))
        assert [p["reason"] for p in problems] == [
            "first row does not immediately follow the generated table header",
        ]

    def test_stale_row_between_caption_and_header_is_flagged(self):
        caption, header, j, k, next_caption = self.PDF_ROWS.split("\n")
        text = "\n".join([caption, "OLD (1,1) stale fields", header, j, k, next_caption])
        problems = self._problems(text)
        assert [p["reason"] for p in problems] == [
            "unexpected catalogue row appears between the caption and table header",
        ]

    def test_anchor_probe_splits_at_ref_and_ignores_hyphenation(self):
        anchors = {"a": "a systematic Tanner-graph connectivity/decomposability audit (Sec.~\\ref{sec:ws0})",
                   "short": "& 6$^{*}$ &"}
        text = rpa._probe("... a systematic Tanner-graph connectivity/decompos-\nability audit (Sec. 4) ...")
        assert rpa.anchor_probe_problems(text, anchors) == ([], ["short"])
        assert rpa.anchor_probe_problems(rpa._probe("a systematic audit"), anchors) == (["a"], ["short"])

    def test_too_short_anchor_fails_the_pdf_check(self):
        rows = {"rows": 1, "problems": []}
        details = {"missing_pdf_text": [], "table_rows": {"css": rows, "pbb": rows},
                   "anchors": {"paper.pdf": {"missing": [], "too_short_to_probe": []}}}
        assert rpa.check_compiled_pdfs_contain_rendered_content(details)["status"] == "pass"
        details["anchors"]["paper.pdf"]["too_short_to_probe"] = ["short"]
        assert rpa.check_compiled_pdfs_contain_rendered_content(details)["status"] == "fail"

    def test_every_committed_anchor_is_long_enough(self):
        for anchors in (rpa.PAPER_TEX_CORRECTED_ANCHOR_SUBSTRINGS, rpa.PAPER_TEX_UNCHANGED_ANCHOR_SUBSTRINGS,
                        rpa.LC_COUNT_ANCHOR_SUBSTRINGS, rpa.SUPPLEMENTAL_TEX_CORRECTED_ANCHOR_SUBSTRINGS):
            assert rpa.anchor_probe_problems("", anchors)[1] == []

    def test_missing_pdftotext_fails_closed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(rpa, "PDFTOTEXT", None)
        pdf = tmp_path / "x.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        assert rpa.pdf_text(pdf) is None and rpa.pdf_text(pdf, raw=True) is None

    @pytest.mark.skipif(rpa.PDFTOTEXT is None, reason="pdftotext not installed")
    @pytest.mark.paper_v2
    def test_committed_outputs_pass(self, committed, fresh_figures):
        assert rpa.figure_output_problems(
            committed["pareto"], committed["ler"], rpa.pdf_text(REPO_ROOT / rpa.FIGURE_OUTPUTS["ler"][0]), fresh_figures,
        ) == []

    @pytest.mark.skipif(rpa.PDFTOTEXT is None, reason="pdftotext not installed")
    @pytest.mark.paper_v2
    def test_committed_supplemental_tables_match_strictly(self):
        import render_catalogue_tables

        cells = rpa.pdf_cell_text(rpa.pdf_text(rpa.SUPPLEMENTAL_PDF_PATH, raw=True))
        pos = 0
        for path in (render_catalogue_tables.CSS_TEX_PATH, render_catalogue_tables.PBB_TEX_PATH):
            tables = rpa.tex_table_specs(path.read_text())
            assert len(tables) > 1
            problems, pos = rpa.table_row_probe_problems(cells, tables, pos)
            assert problems == []


class TestCommittedPdfsEqualFreshCompile:
    def _committed_bytes(self):
        return {name: (rpa.PAPER_DIR / name).read_bytes() for name in ("paper.pdf", "supplemental.pdf")}

    @pytest.mark.paper_v2
    def test_identical_bytes_pass(self):
        fresh = {"tectonic_version": "t", "source_date_epoch": "1", "pdfs": self._committed_bytes()}
        assert rpa.check_committed_pdfs_equal_fresh_compile(fresh)["status"] == "pass"

    @pytest.mark.paper_v2
    def test_a_substituted_pdf_fails(self):
        pdfs = self._committed_bytes()
        pdfs["paper.pdf"] += b"\n%"
        result = rpa.check_committed_pdfs_equal_fresh_compile({"pdfs": pdfs})
        assert result["status"] == "fail"
        assert result["details"]["differing"] == ["paper.pdf"]

    @pytest.mark.paper_v2
    def test_a_missing_fresh_pdf_fails(self):
        pdfs = self._committed_bytes()
        del pdfs["supplemental.pdf"]
        result = rpa.check_committed_pdfs_equal_fresh_compile({"pdfs": pdfs})
        assert result["status"] == "fail"
        assert result["details"]["differing"] == ["supplemental.pdf"]

    def test_missing_tectonic_fails_closed(self, monkeypatch):
        import compile_paper_pdfs

        monkeypatch.setattr(compile_paper_pdfs.shutil, "which", lambda name: None)
        fresh = rpa.fresh_pdf_compiles()
        assert fresh["error"] == "CompileError: tectonic is not on PATH"
        result = rpa.check_committed_pdfs_equal_fresh_compile(fresh)
        assert result["status"] == "fail"
        assert result["details"]["error"] == fresh["error"]

    @pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic not installed")
    @pytest.mark.paper_v2
    def test_an_old_committed_pdf_fails_against_a_real_compile(self, tmp_path, monkeypatch):
        fresh = rpa.fresh_pdf_compiles()
        assert "error" not in fresh
        assert rpa.check_committed_pdfs_equal_fresh_compile(fresh)["status"] == "pass"
        (tmp_path / "paper.pdf").write_bytes((rpa.PAPER_DIR / "2606.02418v1.pdf").read_bytes())
        (tmp_path / "supplemental.pdf").write_bytes((rpa.PAPER_DIR / "supplemental.pdf").read_bytes())
        monkeypatch.setattr(rpa, "PAPER_DIR", tmp_path)
        assert rpa.check_committed_pdfs_equal_fresh_compile(fresh)["details"]["differing"] == ["paper.pdf"]


class TestCampaignScopeConsistency:
    def test_negated_sixth_campaign_mention_is_not_flagged(self):
        paper_text = "five original evolutionary campaigns"
        supp_text = (
            "5 + 9.5 + 21 + 92 + 11 five \\emph{original} evolutionary campaigns "
            "are not counted as a sixth campaign in this section."
        )
        result = rpa.check_campaign_scope_consistency(paper_text, supp_text)
        assert result["status"] == "pass"

    def test_unqualified_sixth_campaign_mention_is_flagged(self):
        paper_text = "five original evolutionary campaigns"
        supp_text = "five \\emph{original} evolutionary campaigns; this was our sixth campaign overall."
        result = rpa.check_campaign_scope_consistency(paper_text, supp_text)
        assert result["status"] == "fail"
        assert "supplemental.tex" in result["details"]["unqualified_stray_mentions"]

    def test_any_stray_mention_in_paper_tex_is_flagged(self):
        paper_text = "five original evolutionary campaigns; a sixth campaign was later added."
        supp_text = "five \\emph{original} evolutionary campaigns"
        result = rpa.check_campaign_scope_consistency(paper_text, supp_text)
        assert result["status"] == "fail"
        assert "paper.tex" in result["details"]["unqualified_stray_mentions"]


class TestBlissRowspaceTerminologyAbsent:
    """RREF decomposes, BLISS only certifies isomorphism. The
    check must be order-sensitive -- the correct phrasing legitimately puts
    'row-space' before 'BLISS' in the same sentence."""

    def test_correct_attribution_order_is_not_flagged(self):
        text = "GF(2) RREF stabilizer-row-space decomposition, with BLISS component-isomorphism certification."
        result = rpa.check_bliss_rowspace_terminology_absent(text, "")
        assert result["status"] == "pass"

    def test_obsolete_bliss_based_rowspace_phrasing_is_flagged(self):
        text = "Decomposability is determined by a BLISS-based row-space decomposition of the stabilizer group."
        result = rpa.check_bliss_rowspace_terminology_absent(text, "")
        assert result["status"] == "fail"
        assert result["details"]["hits"]["paper.tex"]

    def test_obsolete_phrasing_in_supplemental_is_flagged(self):
        text = "The BLISS row-space decomposition step then runs."
        result = rpa.check_bliss_rowspace_terminology_absent("", text)
        assert result["status"] == "fail"
        assert result["details"]["hits"]["supplemental.tex"]


class TestTheorem3Check:
    def test_if_and_only_if_necessity_overclaim_is_flagged(self):
        text = (
            "\\label{app:lc}\n"
            "A pattern is CSS-equivalent if and only if the block-1 rank condition holds.\n"
            "cannot rule out reductions via non-uniform patterns.\n"
            "CSS-inequivalent within the tested families.\n"
            "Non-uniform patterns within $\\{SH, HSH\\}$ on block~1.\n"
            "not all drawn from a single one of the three covered families.\n"
            "have not exhaustively brute-forced them.\n"
            "\\section{Connectivity and decomposability audit}\n"
        )
        result = rpa.check_theorem3_sufficient_only_and_gaps_visible(text)
        assert result["status"] == "fail"
        assert result["details"]["has_necessity_overclaim"] is True

    def test_sufficient_only_framing_with_gaps_visible_passes(self):
        text = (
            "\\label{app:lc}\n"
            "cannot rule out reductions via non-uniform patterns.\n"
            "CSS-inequivalent within the tested families.\n"
            "Non-uniform patterns within $\\{SH, HSH\\}$ on block~1.\n"
            "not all drawn from a single one of the three covered families.\n"
            "have not exhaustively brute-forced them.\n"
            "\\section{Connectivity and decomposability audit}\n"
        )
        result = rpa.check_theorem3_sufficient_only_and_gaps_visible(text)
        assert result["status"] == "pass"


@pytest.mark.paper_v2
class TestBuildReportFullJoin:
    """Real, non-mocked run against the committed final-mode artifacts and
    the current paper.tex/supplemental.tex -- the acceptance check for the
    whole gate. If this fails, WS5 is not actually done: either an artifact
    drifted out of sync, or a prose anchor regressed."""

    @pytest.fixture(scope="class")
    def report(self):
        return rpa.build_report()

    def test_schema_version(self, report):
        assert report["schema_version"] == rpa.RESULT_SCHEMA_VERSION

    def test_every_check_id_present_exactly_once(self, report):
        check_ids = [c["check_id"] for c in report["checks"]]
        assert check_ids == ALL_CHECK_IDS

    def test_all_checks_pass(self, report):
        failing = [c["check_id"] for c in report["checks"] if c["status"] != "pass"]
        assert failing == [], f"failing checks: {failing}"

    def test_all_passed_flag_and_empty_failed_list(self, report):
        assert report["all_passed"] is True
        assert report["failed_check_ids"] == []


class TestRenderMarkdown:
    @pytest.mark.paper_v2
    def test_markdown_contains_every_check_id_and_overall_pass(self):
        report = rpa.build_report()
        md = rpa.render_markdown(report)
        assert "**PASS**" in md
        for check in report["checks"]:
            assert f"## {check['check_id']}" in md


class TestMain:
    @pytest.mark.paper_v2
    def test_main_writes_both_outputs_and_does_not_exit(self, tmp_path, monkeypatch):
        json_out = tmp_path / "publication_reconciliation.json"
        md_out = tmp_path / "publication_reconciliation.md"
        monkeypatch.setattr(sys, "argv", ["reconcile_publication_artifacts.py", "--json-output", str(json_out), "--md-output", str(md_out)])
        rpa.main()  # raises SystemExit only on failure; a clean run returns normally
        assert json_out.exists()
        assert md_out.exists()
