# Manuscript impact report

Mode: **final**. Computed against the final merged manifest (published core plus WS0's verified extension). These are the final-v2 values.

Manifest counts: {"css_classes": 122, "css_novel_classes": 120, "css_bravyi_rediscoveries": 2, "pbb_classes": 1049, "by_distance_certainty": {"exact": 1015, "upper_bound": 156, "reported": 0}, "by_distance_method": {"bposd": 35, "exact_w6": 101, "low_weight_exhaustive": 8, "milp": 987, "milp_audit": 35, "structural": 5}, "extension_css_classes": 23, "extension_pbb_classes": 681, "extension_by_subtype": {"campaign_verified": 684, "pre_verified_css": 20}, "extension_by_method": {"milp": 704}, "ws0_excluded_by_state": {"css": {"unresolved": 0, "permanent_error": 0}, "pbb": {"unresolved": 0, "permanent_error": 0}}}

## tab_codes_decomposability

- Anchor: paper.tex:499-531 (tab:codes)
- Paper claim: 12 selected CSS codes; only row 1 ([[288,24,12]]) is footnoted as decomposable.
- Verdict: **corrected**
- Computed:
```json
{
  "decomposable_count": 9,
  "newly_flagged_count": 8,
  "rows": [
    {
      "already_flagged_decomposable": true,
      "canonical_digest": "dcc66c7f5558166421f39919ec6f58f25013e37f5f693b3151526d650bd1e3a9",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[288,24,12]]",
      "n_components": 2,
      "newly_flagged": false,
      "replica": {
        "base_distance": 12,
        "base_distance_certainty": "exact",
        "base_distance_unavailable": false,
        "base_k": 12,
        "base_label": "[[144,12,12]]",
        "base_n": 144,
        "multiplicity": 2
      }
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "21bd11e4e48be90bc3bd0a7e37c8f820a888fa4df68cf4768359862d425a881c",
      "is_decomposable": false,
      "is_homogeneous_replica": false,
      "label": "[[288,50,8]]",
      "n_components": 1,
      "newly_flagged": false,
      "replica": null
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "dc999bfbcaff05e35f0a2a188acf88da376da81000affaa24a59b88fea027662",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[360,20,<=14]]",
      "n_components": 2,
      "newly_flagged": true,
      "replica": {
        "base_distance": 14,
        "base_distance_certainty": "upper_bound",
        "base_distance_unavailable": false,
        "base_k": 10,
        "base_label": "[[180,10,<=14]]",
        "base_n": 180,
        "multiplicity": 2
      }
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "fda389a9f6a216867d4c965c5a9494b7d9f25f97d70f2754cc37e5255a379aca",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[360,16,<=14]]",
      "n_components": 2,
      "newly_flagged": true,
      "replica": {
        "base_distance": 14,
        "base_distance_certainty": "upper_bound",
        "base_distance_unavailable": false,
        "base_k": 8,
        "base_label": "[[180,8,<=14]]",
        "base_n": 180,
        "multiplicity": 2
      }
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "a8d294ccb52cce6ba62dce30bd84630e3c662e16897d5a5eecc4a05377d07007",
      "is_decomposable": false,
      "is_homogeneous_replica": false,
      "label": "[[288,16,12]]",
      "n_components": 1,
      "newly_flagged": false,
      "replica": null
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "c83d86e573ed0918fa8ae0b50c8fed77b01edab3343bd9cdb3fd5fcb07c9fbb1",
      "is_decomposable": false,
      "is_homogeneous_replica": false,
      "label": "[[144,8,12]]",
      "n_components": 1,
      "newly_flagged": false,
      "replica": null
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "6436f53f16ff03ca194b97ebb765cb15e0a54246331840d7d783922eaf5a131c",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[144,24,6]]",
      "n_components": 2,
      "newly_flagged": true,
      "replica": {
        "base_distance": 6,
        "base_distance_certainty": "exact",
        "base_distance_unavailable": false,
        "base_k": 12,
        "base_label": "[[72,12,6]]",
        "base_n": 72,
        "multiplicity": 2
      }
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "12717b982a3741000d5b412948f10486bc86a69b13ae1d8cadebbfe74fd92cee",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[288,32,6]]",
      "n_components": 4,
      "newly_flagged": true,
      "replica": {
        "base_distance": 6,
        "base_distance_certainty": "exact",
        "base_distance_unavailable": false,
        "base_k": 8,
        "base_label": "[[72,8,6]]",
        "base_n": 72,
        "multiplicity": 4
      }
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "1a19dd4dbc6cfd3e953cc0ac273c361165fd9bf643fa8e9516d1f9cabd139ed9",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[144,54,4]]",
      "n_components": 9,
      "newly_flagged": true,
      "replica": {
        "base_distance": 2,
        "base_distance_certainty": "exact",
        "base_distance_unavailable": false,
        "base_k": 6,
        "base_label": "[[16,6,2]]",
        "base_n": 16,
        "multiplicity": 9
      }
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "11fa0c7ac07498c4988f648286a61178c2b271e607d6f6bfb6a37259386ca4c1",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[360,40,4]]",
      "n_components": 5,
      "newly_flagged": true,
      "replica": {
        "base_distance": 4,
        "base_distance_certainty": "upper_bound",
        "base_distance_unavailable": false,
        "base_k": 8,
        "base_label": "[[72,8,<=4]]",
        "base_n": 72,
        "multiplicity": 5
      }
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "a7c3e06a00d35959083d4951dd16f57529358632bba9556a35db0d181b76295a",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[144,32,2]]",
      "n_components": 8,
      "newly_flagged": true,
      "replica": {
        "base_distance": 2,
        "base_distance_certainty": "exact",
        "base_distance_unavailable": false,
        "base_k": 4,
        "base_label": "[[18,4,2]]",
        "base_n": 18,
        "multiplicity": 8
      }
    },
    {
      "already_flagged_decomposable": false,
      "canonical_digest": "ae61dc7575fc9891eae329ab4e9ba9eb3a49f80976ce67d31886ce4cf285fd3c",
      "is_decomposable": true,
      "is_homogeneous_replica": true,
      "label": "[[360,40,2]]",
      "n_components": 5,
      "newly_flagged": true,
      "replica": {
        "base_distance": 2,
        "base_distance_certainty": "exact",
        "base_distance_unavailable": false,
        "base_k": 8,
        "base_label": "[[72,8,2]]",
        "base_n": 72,
        "multiplicity": 5
      }
    }
  ],
  "total_rows": 12
}
```

## n360_simulated_css_replicas

- Anchor: results/threshold_simulation_milp.json rows 4-5; fig_ler_curves.py
- Paper claim: Both n=360 simulated CSS codes presented without replica disclosure.
- Verdict: **corrected**
- Computed:
```json
{
  "replicas": [
    {
      "base_distance": 14,
      "base_distance_certainty": "upper_bound",
      "base_distance_unavailable": false,
      "base_k": 8,
      "base_label": "[[180,8,<=14]]",
      "base_n": 180,
      "label": "[[360,16,<=14]]",
      "multiplicity": 2
    },
    {
      "base_distance": 14,
      "base_distance_certainty": "upper_bound",
      "base_distance_unavailable": false,
      "base_k": 10,
      "base_label": "[[180,10,<=14]]",
      "base_n": 180,
      "label": "[[360,20,<=14]]",
      "multiplicity": 2
    }
  ]
}
```

## max_k_connected_simulated_d12plus

- Anchor: paper.tex:660,767 ("1.7x as many logical qubits")
- Paper claim: Indecomposable codes with d>=12 encode up to 1.7x the gross code's k ([[360,20,<=14]], k=20 vs k=12).
- Verdict: **corrected**
- Computed:
```json
{
  "corrected_best_d": 12,
  "corrected_best_k": 16,
  "corrected_best_n": 288,
  "corrected_ratio": 1.3333333333333333,
  "gross_code_k": 12,
  "note": "The old cited code is a homogeneous replica (see n360_simulated_css_replicas); restricted to connected, simulated, d>=12 CSS codes the true maximum is k=16 at n=288.",
  "old_cited_code": "[[360,20,<=14]]",
  "old_cited_k": 20,
  "old_ratio": 1.6666666666666667
}
```

## 144_54_4_ninefold_replica

- Anchor: paper.tex:447,525 ("highest-k Campaign 4 codes", tab:codes row)
- Paper claim: [[144,54,4]] presented without replica disclosure.
- Verdict: **corrected**
- Computed:
```json
{
  "replica": {
    "base_distance": 2,
    "base_distance_certainty": "exact",
    "base_distance_unavailable": false,
    "base_k": 6,
    "base_label": "[[16,6,2]]",
    "base_n": 16,
    "multiplicity": 9
  }
}
```

## univariate_css_decomposability

- Anchor: paper.tex:553 (envelope discussion of univariate codes)
- Paper claim: Univariate CSS codes achieve k=8*ell/3 but d<=4; decomposability not discussed.
- Verdict: **corrected**
- Computed:
```json
{
  "all_decomposable": true,
  "decomposable_univariate_css": 12,
  "total_univariate_css": 12
}
```

## connected_css_k_maxima

- Anchor: paper.tex:571,580-582 (tab:comparison "Ours CSS (max k)")
- Paper claim: Max-k CSS comparison at n=144/288/360 does not exclude decomposable codes.
- Verdict: **corrected**
- Computed:
```json
{
  "connected_k_maxima_by_n": {
    "144": 38,
    "288": 74,
    "360": 28
  }
}
```

## 360_60_6_fivefold_pbb_replica

- Anchor: paper.tex:492 ("highest encoding rate among all non-CSS codes with d>=6")
- Paper claim: [[360,60,6]] presented as the highest-rate non-CSS code with d>=6, without replica disclosure.
- Verdict: **corrected**
- Computed:
```json
{
  "replica": {
    "base_distance": 6,
    "base_distance_certainty": "exact",
    "base_distance_unavailable": false,
    "base_k": 12,
    "base_label": "[[72,12,6]]",
    "base_n": 72,
    "multiplicity": 5
  }
}
```

## max_connected_pbb_k

- Anchor: paper.tex:492 (highest-rate non-CSS claim, same anchor as the 360,60,6 replica)
- Paper claim: [[360,60,6]] (k=60) implicitly presented as the highest-k non-CSS code with d>=6.
- Verdict: **corrected**
- Computed:
```json
{
  "corrected_max_connected_pbb_d": 2,
  "corrected_max_connected_pbb_k": 24,
  "corrected_max_connected_pbb_n": 72
}
```

## tab_pbb_best_rows_connected

- Anchor: paper.tex:457-482 (tab:pbb_best)
- Paper claim: 8 representative PBB codes, one per lattice, presented without a connectivity check.
- Verdict: **confirmed**
- Computed:
```json
{
  "all_connected": true,
  "rows": [
    {
      "is_connected": true,
      "label": "[[360,12,<=24]]"
    },
    {
      "is_connected": true,
      "label": "[[360,12,<=20]]"
    },
    {
      "is_connected": true,
      "label": "[[144,12,12]]"
    },
    {
      "is_connected": true,
      "label": "[[180,6,<=20]]"
    },
    {
      "is_connected": true,
      "label": "[[72,12,6]]"
    },
    {
      "is_connected": true,
      "label": "[[108,8,10]]"
    },
    {
      "is_connected": true,
      "label": "[[36,4,6]] (3,6)"
    },
    {
      "is_connected": true,
      "label": "[[36,4,6]] (6,3)"
    }
  ]
}
```

## highest_k_connected_exact_d12

- Anchor: paper.tex:458,568 (Sec. families text and fig:pareto caption, "highest-k indecomposable weight-6 CSS code at d=12")
- Paper claim: Among weight-6 codes the highest-k indecomposable code at d=12 is [[288,16,12]] (k=16); across all check weights a weight-8 [[360,18,12]] reaches k=18.
- Verdict: **corrected**
- Computed:
```json
{
  "note": "Reframed as 'highest-k CONNECTED CSS code with certified EXACT d=12'. Restricted to weight-6 (trinomial A,B) codes -- matching the caption's own weight-6/weight-8 breakdown in the following sentence -- the original k=16 value at [[288,16,12]] holds. Restricted to NO weight bound across the full current CSS manifest, a weight-8 (mixed-monomial) code exceeds it: n=360, k=18. The paper states both scopes, so the verdict is 'corrected' while the paper's two numbers match these computed values.",
  "unrestricted_best": {
    "k": 18,
    "n": 360,
    "weight6": false
  },
  "unrestricted_exceeds_weight6_scoped": true,
  "weight6_scope_matches_original_k16_claim": true,
  "weight6_scoped_best": {
    "k": 16,
    "n": 288,
    "weight6": true
  }
}
```

## ler_figure_replica_relabeling

- Anchor: paper.tex figures/fig_ler_curves.pdf legend
- Paper claim: LER curves for replica codes were labeled with their full (n,k,d), not their base component.
- Verdict: **corrected**
- Computed:
```json
{
  "relabeled_curves": [
    {
      "curve_id": "threshold_simulation_milp:1",
      "displayed_label": "[[288,24,12]] $=$ [[144,12,12]]$^{\\oplus2}$"
    },
    {
      "curve_id": "threshold_simulation_milp:5",
      "displayed_label": "[[360,20,$\\leq$14]] $=$ [[180,10,$\\leq$14]]$^{\\oplus2}$"
    }
  ],
  "total_curves": 10
}
```

## lc_equivalence_counts

- Anchor: paper.tex:462,488 (11/357 LC-equivalence split)
- Paper claim: 11 of 368 PBB codes are CSS-equivalent under tested single-qubit Clifford patterns (10 non-uniform Hadamard, 1 uniform S); 357 are not.
- Verdict: **confirmed**
- Computed:
```json
{
  "not_found_in_tested_families": 988,
  "proved_css": 61,
  "total": 1049
}
```
