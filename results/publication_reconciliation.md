# Publication reconciliation report

Overall: **PASS**

## render_index_source_hashes_fresh

- Status: **pass**
- catalogue_render_index.json's recorded source-file hashes match the current committed artifacts (no stale render since a source last changed).
- Details:
```json
{
  "checked": [
    "catalogue_connectivity_audit.jsonl",
    "catalogue_extension_label_map_v2.json",
    "catalogue_manifest.json",
    "css_label_map_v1.json",
    "pbb_label_map_v1.json",
    "pbb_lc_audit_v2.jsonl"
  ],
  "mismatches": {}
}
```

## manifest_connectivity_digest_sets_match

- Status: **pass**
- Every manifest record has a connectivity-audit row and vice versa.
- Details:
```json
{
  "connectivity_count": 1171,
  "manifest_count": 1171,
  "only_in_connectivity": [],
  "only_in_manifest": []
}
```

## lc_audit_covers_all_pbb_digests

- Status: **pass**
- pbb_lc_audit_v2.jsonl's digest set exactly equals the manifest's PBB digest set.
- Details:
```json
{
  "lc_row_count": 1049,
  "only_in_lc_audit": [],
  "only_in_manifest_pbb": [],
  "pbb_count": 1049
}
```

## lc_summary_counts_match_rows

- Status: **pass**
- pbb_lc_audit_v2_summary.json's lc_conclusion_counts match a fresh tally of pbb_lc_audit_v2.jsonl.
- Details:
```json
{
  "expected": {
    "not_found_in_tested_families": 988,
    "proved_css": 61
  },
  "recorded": {
    "not_found_in_tested_families": 988,
    "proved_css": 61
  },
  "row_count": 1049
}
```

## core_pbb_lc_counts_match_paper_claim

- Status: **pass**
- Filtering pbb_lc_audit_v2.jsonl to origin=='published_core' PBB digests reproduces the paper's 11/357 (10 non-uniform Hadamard + 1 uniform S) core LC split (paper.tex old lines 193, 462, 488, 1029, 1083).
- Details:
```json
{
  "core_row_count": 368,
  "hadamard": 10,
  "not_found_in_tested_families": 357,
  "proved_css": 11,
  "uniform_s": 1
}
```

## full_v2_lc_counts_match_paper_claim

- Status: **pass**
- pbb_lc_audit_v2_summary.json's full-catalogue LC split matches the paper's 61/988 full-v2 figure (paper.tex old lines 1029, 1083; current 194, 1113).
- Details:
```json
{
  "lc_conclusion_counts": {
    "not_found_in_tested_families": 988,
    "proved_css": 61
  }
}
```

## pareto_panels_match_filter_rules

- Status: **pass**
- pareto_figure_index.json's 4 panels are non-empty and exactly match the connected/distance-threshold filter rules in plot_pareto_frontier.py, re-derived independently from the manifest + connectivity audit; every point's coordinates, evidence tier, marker, frontier flag and d_min status match the manifest record.
- Details:
```json
{
  "content_problems": [],
  "mismatches": {},
  "panel_counts": {
    "fom_css": 55,
    "fom_pbb": 955,
    "kd_css": 56,
    "kd_pbb": 1016
  }
}
```

## ler_replica_relabeling_matches_connectivity

- Status: **pass**
- ler_figure_index.json has at least one curve; per curve, is_relabeled_replica/base_component_digest match the connectivity audit's is_homogeneous_replica/base_component_digest, and the family, displayed [[n,k,d]] label and plotted samples match the manifest record and the curve's raw source row.
- Details:
```json
{
  "content_problems": [],
  "curve_count": 10,
  "mismatches": []
}
```

## ler_figure_bound_to_code_identity

- Status: **pass**
- ler_code_identity.json equals a fresh rebuild; every LER figure curve is an identity raw curve with the same source row, digest, family and noise model, its source file has the recorded sha256, and each relabeled replica matches its derived base curve.
- Details:
```json
{
  "curve_count": 10,
  "problems": []
}
```

## extension_label_map_bijects_manifest

- Status: **pass**
- catalogue_extension_label_map_v2.json's digest set is a label-bijection with the manifest's origin=='verified_extension' records, split by CSS/PBB, with labels scoped per block length n and unique across the frozen v1 maps and the extension map; its records equal the renderer's minting rules (expected_extension_records); and its schema/encoder versions, counts and v1-map hashes equal what the freeze writes (extension_map_metadata_problems).
- Details:
```json
{
  "label_map_counts": {
    "css": 23,
    "pbb": 681
  },
  "manifest_extension_counts": {
    "css": 23,
    "pbb": 681
  },
  "metadata_problems": [],
  "minting_error": null,
  "mismatches": {},
  "records_differing_from_minting_rules": [],
  "records_equal_minting_rules": true
}
```

## render_index_covers_manifest_exactly_once

- Status: **pass**
- catalogue_render_index.json's css_table+pbb_table rows exactly cover the (non-empty) manifest's digest set; every PBB row is a distinct digest and every CSS row a distinct representation_fingerprint.
- Details:
```json
{
  "css_row_count": 248,
  "duplicate_css_fingerprints": [],
  "duplicate_pbb_digests": [],
  "empty_manifest": false,
  "only_in_manifest": [],
  "only_in_render_index": [],
  "pbb_row_count": 1049,
  "unique_digests": 1171
}
```

## render_index_row_values_match_sources

- Status: **pass**
- Every catalogue_render_index.json row carries its manifest record's block length, label, distance cell text, connectivity-audit is_connected/is_decomposable and (PBB) LC-audit lc_conclusion; each CSS class has one row per manifest representation; no table is empty.
- Details:
```json
{
  "problem_count": 0,
  "problems": []
}
```

## rendered_catalogue_outputs_byte_identical

- Status: **pass**
- css_catalog_tables.tex, pbb_catalog_tables.tex, all_codes.md and catalogue_render_index.json are byte-identical to an in-memory render from the current manifest, connectivity audit, LC audit and label maps.
- Details:
```json
{
  "checked": [
    "paper/2606.02418/all_codes.md",
    "paper/2606.02418/css_catalog_tables.tex",
    "paper/2606.02418/pbb_catalog_tables.tex",
    "results/catalogue_render_index.json"
  ],
  "stale": []
}
```

## figure_outputs_bound_to_indexes

- Status: **pass**
- Each figure index records the sha256 of its PDF and PNG and the files on disk match; the committed index and files equal a fresh render of the figure script into a temp dir; the LER PDF's text shows every curve's displayed label in legend order (math glyphs such as <= carry no extractable text).
- Details:
```json
{
  "problems": []
}
```

## compiled_pdfs_contain_rendered_content

- Status: **pass**
- pdftotext -raw of supplemental.pdf shows each rendered CSS then PBB catalogue table as one contiguous run of its rows: every cell (polynomials, k, d, FOM, Conn., LC and the other columns, with their marker glyphs) starts at a word boundary where the previous cell ends, the first row immediately follows the generated header with no stale row between caption and header, only page breaks may interrupt a table, and the next caption or section heading follows its last row. pdftotext of paper.pdf / supplemental.pdf shows a plain-text probe of every TeX anchor. Proves text content, not figure pixels.
- Details:
```json
{
  "anchors": {
    "paper.pdf": {
      "missing": [],
      "too_short_to_probe": []
    },
    "supplemental.pdf": {
      "missing": [],
      "too_short_to_probe": []
    }
  },
  "missing_pdf_text": [],
  "table_rows": {
    "css": {
      "problems": [],
      "rows": 248,
      "tables": 3
    },
    "pbb": {
      "problems": [],
      "rows": 1049,
      "tables": 6
    }
  }
}
```

## committed_pdfs_equal_fresh_compile

- Status: **pass**
- paper.pdf and supplemental.pdf are byte-identical to a fresh tectonic compile of paper.tex and supplemental.tex into a temp dir with the pinned SOURCE_DATE_EPOCH and UTC timezone (scripts/compile_paper_pdfs.py). The compiler retains TeX logs and fails on unresolved references or citations, a missing tectonic, or any other compile failure.
- Details:
```json
{
  "build_timezone": "UTC",
  "differing": [],
  "error": null,
  "pdfs": {
    "paper.pdf": {
      "committed_sha256": "97349824955d6320c106710f9bacb4e0458807b73095754c684ddba66cffed3b",
      "fresh_sha256": "97349824955d6320c106710f9bacb4e0458807b73095754c684ddba66cffed3b"
    },
    "supplemental.pdf": {
      "committed_sha256": "db814ad9f375ea6d82f58b2d2fd308a75e472f3ff18f2ae363a5f32bc030aeed",
      "fresh_sha256": "db814ad9f375ea6d82f58b2d2fd308a75e472f3ff18f2ae363a5f32bc030aeed"
    }
  },
  "source_date_epoch": "1791504000",
  "tectonic_version": "Tectonic 0.17.0"
}
```

## manuscript_impact_report_fresh

- Status: **pass**
- results/manuscript_impact.json exactly matches a fresh re-run of scripts/manuscript_impact_report.py's build_report() against the current artifacts (no stale, unregenerated report).
- Details:
```json
{}
```

## tab_codes_footnotes_match_decomposability

- Status: **pass**
- Every tab:codes row's otimes (homogeneous-direct-sum) footnote marker is present iff the connectivity audit flags that row's digest decomposable.
- Details:
```json
{
  "mismatches": [],
  "row_count": 12,
  "table_rows_found": 12
}
```

## paper_tex_corrected_anchor_substrings_present

- Status: **pass**
- Every named historical anchor's expected text is present verbatim in paper_tex_corrected.
- Details:
```json
{
  "checked": [
    "extension_scope_campaigns_1_3",
    "old_100",
    "old_239",
    "old_324",
    "old_434",
    "old_436",
    "old_51",
    "old_52",
    "old_731",
    "old_759",
    "old_96",
    "tab_codes_legacy_144_24_6",
    "tab_useful_ceiling_block",
    "tab_useful_split_counts"
  ],
  "missing": {}
}
```

## paper_tex_unchanged_anchor_substrings_present

- Status: **pass**
- Every named historical anchor's expected text is present verbatim in paper_tex_unchanged.
- Details:
```json
{
  "checked": [
    "old_102",
    "old_1029"
  ],
  "missing": {}
}
```

## supplemental_tex_corrected_anchor_substrings_present

- Status: **pass**
- Every named historical anchor's expected text is present verbatim in supplemental_tex_corrected.
- Details:
```json
{
  "checked": [
    "old_50",
    "trust_filter_rows_show_milp_bound",
    "utility_counts_split_by_evidence"
  ],
  "missing": {}
}
```

## paper_tex_lc_counts_anchor_substrings_present

- Status: **pass**
- Every named historical anchor's expected text is present verbatim in paper_tex_lc_counts.
- Details:
```json
{
  "checked": [
    "old_1029_1111",
    "old_1083_1113",
    "old_193",
    "old_462_483",
    "old_488_509"
  ],
  "missing": {}
}
```

## campaign_scope_consistency

- Status: **pass**
- paper.tex/supplemental.tex consistently scope the 'five original campaigns' language; any 'sixth campaign'/'six campaigns' mention in supplemental.tex's 7d/7e disclosure is explicitly negated, and none appears unqualified anywhere.
- Details:
```json
{
  "has_five_original_paper": true,
  "has_five_original_supp": true,
  "unqualified_stray_mentions": {}
}
```

## theorem3_sufficient_only_and_lc_gaps_visible

- Status: **pass**
- app:lc's LC-CSS-equivalence characterization ('Theorem 3') makes no 'if and only if' necessity claim, states the CSS-inequivalent-within-tested-families caveat, and both coverage gaps (a)/(b) remain visible.
- Details:
```json
{
  "has_caveat": true,
  "has_gap_a": true,
  "has_gap_b": true,
  "has_inequivalent_within_tested": true,
  "has_necessity_overclaim": false,
  "has_not_exhaustive": true
}
```

## bliss_rowspace_terminology_absent

- Status: **pass**
- No prose or script uses the obsolete 'BLISS-based row-space decomposition' attribution: decomposition is GF(2) RREF's job, BLISS only certifies component isomorphism.
- Details:
```json
{
  "hits": {}
}
```
