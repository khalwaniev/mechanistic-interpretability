# Depth-dependent causal sensitivity and directional reversal in Drex Max V3
**Research manuscript.** [Interactive article](index.html). Author: Ahmad Zulfikar Alwani. Evidence limitations and version information are documented below and in [research history](HISTORY.md).

## Abstract

Generalist game agents must map visual evidence to legal actions. We examine causal sensitivity of the final decision position in the authentic Drex Max V3 checkpoint, using crossed original synthetic steering scenes and matched counterfactual, nuisance and magnitude-matched random interventions. In the initial 477-forward experiment, independent DEV localization selected Block 47; all 24 held-out paired seeds were behaviorally eligible. The target-minus-nuisance effect was 0.600 temperature-scaled log-odds (95% within-design interval 0.556–0.645), but no target intervention transferred the full legal argmax. Its compact evidence transfer retains the raw ledger but omits 135 activation files; their independent byte audit remains pending. A subsequent exploratory 285-forward depth experiment on eight fresh paired origins passed all frozen gates and independently verified all 199 saved BF16 activation tensors. The mean target effect increased from 0.445 at Block 47 to 5.499 at Block 55, while donor-action transfers remained 0/16 at each intermediate site; terminal Block 63 transferred all 16 decisions, as expected from the endpoint intervention. The left-minus-right effect reversed from +0.612 at 47 to −2.354 at 55. Independently reconstructed projections of donor-aligned displacement at the readout were 0.041 and 0.453 for the two intermediate sites, respectively. These findings establish depth-dependent whole-vector intervention sensitivity and contextual resistance within the tested synthetic design. Different cross-layer displacement magnitudes preclude interpreting the effect ratio as intrinsic per-unit gain. A newly reconstructed linear-readout decomposition shows strong right-specific residual opposition at 47 (−0.455 log-odds) but nearly equal residual opposition at 55 (−2.021 left, −2.061 right), where greater right donor-aligned propagation explains the reversal. Neither a unique natural circuit, a material native GGA bottleneck, nor a competitive performance improvement is established.

## 1. Research question and contribution

**Question.** Under a fixed legal action menu and matched visual context, can an upstream decision-state interchange transfer direction-specific steering evidence beyond same-label visual changes and nonspecific activation disruption?

This is a causal-localization question, not a claim to a new activation-patching algorithm. Related work establishes causal abstraction and activation patching as methods for testing internal computational hypotheses ([Geiger et al.](https://arxiv.org/abs/2106.02997), [Zhang and Nanda](https://arxiv.org/abs/2309.16042)). The distinctive target is the exact GGA competition decision checkpoint and a tested contrast defined on deliverable action choices, not next-token probabilities or an external proxy head.

The contribution is threefold: (1) source-grounded characterization of the decision interface and its algebraic invariant; (2) a frozen crossed visual task and nuisance-matched causal test, with independent site selection and controlled full-action interpretation; (3) a bridge from a bounded neural intervention to agent-level diagnosis for GGA, without equating synthetic performance with game score.

## 2. Architectural understanding

The pinned public starter (scriptVersionId 373158819; model instance 1053626, [Drex Max V3 model package](https://www.kaggle.com/models/nace-ai/drex-max/Transformers/v1/1)) imports its bundled DecisionModel and supplies one RGB screenshot, a brief, controls, previous issued action and a fixed ordered 255-option question. The source chooses the maximum-probability legal option; unlike an autoregressive coordinate/JSON policy, this path does not generate a variable-length action string. This does not establish comparative semantic competence, latency or gameplay quality.

The source/config-defined 27B hybrid Qwen backbone has a 27-block vision encoder, a multimodal sequence, and 64 decoder blocks (48 Gated DeltaNet and 16 full-attention blocks as described for this release). The decision template uses positional codes; full attention uses the original noncausal mask, while DeltaNet remains causal. Those are source/config facts, not a measured explanation of the model's behavior. The approved runner targets homologous post-residual outputs at zero-based blocks 15, 31, 47 and the final prompt position. The readout is a bias-free linear mapping from a 5,120-dimensional normalized decision state to 255 logits. Native loader, processor, BF16 precision, attention path, no gradient and no cache reuse across conditions must be witnessed at runtime. The architecture here establishes candidate boundaries, **not** evidence that any particular block carries the relation.

![Architecture and exact intervention boundary](figures/architecture.svg)

For final readout input h, weights W and positive temperature T, the distribution is

$$z=Wh,\qquad p(a\mid h)=\frac{\exp(z_a/T)}{\sum_b\exp(z_b/T)}.$$

For the fixed options R and L (zero-based indices 4 and 3),

$$m(h)=\log\frac{p(R\mid h)}{p(L\mid h)}=\frac{z_R-z_L}{T}=\frac{(w_R-w_L)^\top h}{T}.$$

The comparative margin is not a binary policy: the full argmax may be any of 255 options. A full pre-readout donor-state replacement should reproduce the entire donor-centered logit vector and argmax (within the fixed 0.02 log-odds tolerance). This is an algebraic instrumentation control, not evidence of a reasoning mechanism.

## 3. Matched intervention methodology

The authoritative design is SS1's investigation (privately archived) with mandatory replacements in Advisor §§3–4 (privately archived). The executed implementation is expected at d7c2d0b (privately archived); the audit must verify the actual embedded notebook bytes.

### 3.1 Stimuli and baseline analysis (M1)

The original geometric RGB images are 640×480. A filled player and outlined goal define a horizontal steering decision; a small edge decoration is fixed within each seed. The action menu, brief, controls and previous-action field stay fixed. Let a be the fixed-role anchor and d the style-specific distance. The moving object lies at a−d and a+d in two opposite-label main scenes. The associated nuisance donor lies at a−3d or a+3d: the *same movable object* shifts by 2d, just as in the target main-to-main swap, but the correct direction is unchanged. The nuisance may legitimately change confidence, so it is measured rather than assumed to have zero effect.

![Actual generated frozen matched scenes](figures/stimulus_geometry.svg)

DEV consists of eight seeds (101–108), independent in appearance from 24 confirmation seeds (201–224). Each confirmation style stratum contains the Cartesian product of two fixed roles and three anchors 320−2d, 320, 320+2d, with d = 40, 48, 56, 48 across styles. The exact manifests define y, decoration, pixels and labels. No result-dependent exclusions or scene search are permitted.

**Completed CPU baseline result.** The frozen analysis function was run on the actual manifest coordinates (not on model outputs). The single-coordinate thresholds are fit exclusively on the 16 DEV main scenes, then evaluated on the 48 confirmation main scenes.

| Classifier | DEV errors / 16 | Confirmation errors / 48 |
|---|---:|---:|
| Always left | 8 | 24 |
| Always right | 8 | 24 |
| Player x threshold (296 px; reversed orientation) | 6 | 20 |
| Goal x threshold (296 px; direct orientation) | 6 | 20 |
| Goal relative to screen center | 6 | 20 |
| Nearest object relative to center | 8 | 24 |

Thus absolute coordinates are a meaningful rival but cannot solve the complete crossed task. This does not demonstrate that Drex solved it or used a comparison algorithm. The action label and signed relation remain collinear under the fixed controls.

### 3.2 Limited localization (M2)

First, qualify original checkpoint and numerical parity, then evaluate all four clean scenes per DEV seed. On DEV 101–104 only, patch both directions with target and nuisance donors at each eligible site. Select the highest mean directed target-minus-nuisance effect with both direction means positive; if within 0.02 of best, prefer site 31, otherwise the earlier candidate. Validate the winner independently on DEV 105–108. Require positive mean and both direction means. Self-patching and pre-readout swaps on all eight DEV seeds verify instrumentation. Freeze the selected site before accessing confirmation. The selection score is exploratory, not a confirmatory estimate.

### 3.3 Interchange and statistics (M3)

At selected block l, replace the final-position recipient vector h_r by the matched donor h_t, leaving the other sequence slices exactly unchanged at the boundary and recomputing downstream. Confirmation contains four clean captures per seed and two main recipients, each with five edited conditions:

- Self: h_r;
- Target: h_t (opposite label);
- Nuisance: h_n (same label, equal pixel displacement of the same object);
- Random ±: h_r ± ||h_t−h_r||u, where u is an independently seeded unit Gaussian direction; record actual post-BF16 norm and projection.

For recipient r, let s_r be the desired donor sign (+1 right, −1 left). Define

$$A_{ir}=s_r(m_t-m_s),\qquad N_{ir}=s_r(m_n-m_s),$$

$$U_{ir}=\tfrac12(|m_+-m_s|+|m_--m_s|),\qquad D_i=\tfrac12\sum_r(A_{ir}-N_{ir}),\qquad Q_i=\tfrac12\sum_r(A_{ir}-U_{ir}).$$

D measures the direction-matched visual specificity; Q compares against absolute disruption. Antithetic signed responses are not averaged in U because cancellation could hide damage. Report each seed and direction, both fixed roles and styles, unrelated action mass/entropy and donor argmax flips. The 24 seeds, not directions or forwards, are the analysis clusters. Use the frozen 10,000-resample PCG64 seed 90701 stratified bootstrap, six clusters resampled within each of four styles and equal style weights; percentile interpolation is linear. These intervals describe stability within this finite design, not calibrated population uncertainty over real games.

Behavioral eligibility requires DEV correct margin sign on both mains in ≥6/8 pairs and correct full argmax in ≥4/8, plus a valid signed pair with both outward margins correct in each role. Confirmation requires ≥18/24 sign-correct pairs and ≥12/24 full-argmax-correct pairs (role minima 9/12, 6/12), and ≥36/48 correct-sign outward scenes (≥18/24 per role). Ties fail. No interpretive rescue by dropping unfavorable seeds.

A positive margin finding requires mean D ≥0.20, bootstrap lower D >0, positive Q and lower Q >0, positive A and D in each direction, positive role D and leave-one-style-out D, and no excess unrelated target winners versus self. Full-action transfer additionally requires positive paired donor-flip contrasts versus nuisance and random controls with lower intervals >0. Missing assignments, failed parity, wrong site or material integrity discrepancies preclude confirmatory interpretation.

## 4. Empirical evidence and reproducibility

### 4.1 Execution and independent audit

The authenticated version-addressed retrieval reports Kaggle first-study notebook version 2, COMPLETE (the receipt does not expose the numeric script-version ID), RTX Pro 6000, internet disabled, original GGA competition attachment and exact original model instance. Independently decoded the bundle SHA-256 `28b805b39fa897af39e174586cdd748dbcd5314906e0a20d3f676038bcf24444`; all nine Git-tracked payloads match the Git blob identities of d7c2d0b (eight implementation/manifest files plus the original notebook; inventory is separately hashed). All 16 included source/output checksum entries match; the other 135 entries are activation NPZ files preserved on WSL but omitted from the compact transfer. Their existence is reported by the owner and their fingerprints recorded; their bytes are not independently verified here. No material inconsistency was found in the supplied ledger. **Ledger-level result verified; full artifact-integrity certification pending NPZ transfer.**

| Stage | Attempted | Completed |
|---|---:|---:|
| Qualification | 13 | 13 |
| DEV clean | 32 | 32 |
| DEV selection | 48 | 48 |
| DEV validation | 16 | 16 |
| DEV self | 16 | 16 |
| DEV readout | 16 | 16 |
| Confirmation | 336 | 336 |
| Total | 477 | 477 |

No duplicate, unmatched or incomplete assignments; exact ordered schedule. Notebook elapsed 974.304 s (16.24 min); measured mean confirmation call 1.005 s. This is not the platform's charged time. All qualification parity comparisons (7), DEV self (16), DEV readout (16) and confirmation self (48) have exactly zero drift in all 255 centered scaled logits and the L/R margin. Recorded one-vector hook witnesses, token and mask consistency, norm receipts, selected site, and runtime/mount metadata were checked. No independent live model rerun was performed.

### 4.2 Behavior and localization

DEV: 8/8 pairs with both margin signs and full argmax correct, 16/16 outward signs. Held-out: 24/24 pairs both signs and full argmax correct, 48/48 outward signs, all roles and styles pass. Constant and fitted coordinate baselines fail on substantial fractions (Section 3). This is strong competence on the specified finite synthetic domain only.

![Held-out correct-direction margins](figures/v2_confirmation_competence.svg)

| Zero-based post-block site | DEV mean D | Left-donor D | Right-donor D | Eligible |
|---|---:|---:|---:|---|
| 15 | −0.0465 | ≈0 | −0.0929 | No |
| 31 | 0.0077 | 0.0155 | 0 | No |
| **47** | **0.5886** | **1.1153** | **0.0620** | **Yes** |

Independent DEV validation D=0.5499 (left 0.9913; right 0.1084), both positive. The independently recomputed site agrees with frozen site 47. All three sites are `Qwen3_5DecoderLayer` full-attention blocks; their output is after attention residual and MLP residual addition. Therefore the localization is to a **post-block state**, not an attention head or even specifically the attention submodule. A failed early-site patch is not evidence that the layer has no task information.

### 4.3 Prespecified confirmation

| Contrast | Mean | 95% stratified interval | Decision |
|---|---:|---:|---|
| D target minus nuisance | 0.6002 | [0.5563, 0.6454] | Pass |
| Q target minus random disruption | 0.2749 | [0.2323, 0.3156] | Pass |
| Donor flip minus nuisance | 0 | [0, 0] | No transfer |
| Donor flip minus random | 0 | [0, 0] | No transfer |

Both direction means A and D are positive; both role D means are positive (player 0.6635; goal 0.5370); all style means and leave-one-style-out means are positive (LOSO 0.5731–0.6179). No unrelated winner in any arm; zero donor argmax flips in all 48 target replacements and all controls. Thus the original aggregate margin-specificity gate passes at ledger level, and the distinct action-transfer gate fails. This was the frozen criterion; no post-hoc weakening or addition.

![All measured seed-cluster contrasts and prespecified intervals](figures/v2_confirmation_contrasts.svg)

### 4.4 Directional asymmetry and output-level mechanism (exploratory decomposition)

| Donor action | A | N | U | D | Q | A > 0 | Q > 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Left | 0.780 | −0.181 | 0.152 | 0.960 | 0.627 | 24/24 | 24/24 |
| Right | 0.114 | −0.126 | 0.191 | 0.240 | **−0.077** | 15/24 | 8/24 |

Left-minus-right directed A difference =0.666 (exploratory paired style-stratified interval [0.565, 0.772]); D difference=0.720 [0.604, 0.839]. Q is negative for right donors on average: **the aggregate positive finding should not be interpreted as two equally specific mechanisms**. This directional breakdown was motivated by the observed results; intervals are descriptive within-design stability, not a newly preregistered decision gate.

Each reciprocal target displacement has identical Euclidean norm by construction and by the recorded metrics: mean 25.6494, approximately 26.1% / 25.8% of the recipient norm (left/right). Hence differing absolute target magnitude cannot explain the asymmetry. The outward nuisance norm differed by direction (8.09 vs 13.04); it is equal pixel displacement, not equal activation displacement. The random comparison protects the aggregate result against simple magnitude-matched disruption, not the right direction separately.

Let delta_z be target minus self scaled logits. Subtracting the mean delta_z across the 253 unrelated action slots from the donor and recipient logit shifts separately provides a shift-invariant decomposition. For left donors the mean donor-relative shift is +0.595, recipient-relative shift −0.184; right donors +0.040 and −0.073. The left response is primarily donor promotion, with some recipient suppression. The small right response lacks parallel donor promotion. This establishes an *output-level decomposition*, not attribution to individual neurons, attention heads, or weights.

![Directional specificity, surviving winner gap and centered logit decomposition](figures/v2_directional_mechanism.svg)

The recipient-minus-donor margin before patch was 9.030 for left donors and 8.349 for right donors. After target replacement it remained 8.251 and 8.235 (minimum across directions 6.692). Average individual fraction of the recipient decision gap closed was 8.74% and 1.22%, respectively. In every target trial the original recipient remained the full argmax. Thus the proximate cause of absent transfer is **insufficient margin displacement**, not an unrelated third action stealing the argmax. The donor's rank after patch was on average 3.00 / 2.08 for left/right. The large pre-existing winner gap and weak donor-specific propagation are compatible with downstream robustness to single-position edits.

### 4.5 Stronger mechanistic implication: context dependence of the Block 47 state

Consider two clean scenes a,b with decision states h_a,h_b at block 47, and all remaining downstream inputs/sequence state denoted c_a,c_b. Write m_a=F(h_a,c_a), m_b=F(h_b,c_b). The two patches are F(h_b,c_a) and F(h_a,c_b). If the single post-block decision state were a context-independent sufficient state for the margin, F(h,c)=g(h), both target swaps would reproduce the respective clean donor margins and their donor-directed effects would equal the full clean contrast, symmetrically. This is true even for nonlinear g. The recorded exact replacement witness and reciprocal effects are inconsistent with this sufficiency model: the mean per-pair fraction of the full clean contrast transferred is only 4.58% left and 0.60% right, and neither direction changes choice. Conversely the native pre-readout control reproduces donor logits exactly. This is evidence that the single position at block 47 is not a context-independent sufficient decision state, under the verified intervention semantics and subject to activation-file verification. It is stronger than saying merely that a statistical effect is small.

Plausible competing explanations include later attention integrating unpatched visual/text positions, distributed residual state, context-dependent normalization or nonlinear transformations, and asymmetric action readout geometry. The experiment does not distinguish them. A simple common additive logit shift cannot explain the observed directional contrast. Nor can equal-norm perturbations prove equal semantic direction or natural feature usage.

### 4.6 Reproduction and follow-up

The restricted research archive contains source, checksums, raw outputs and NPZ. Run the existing strict audit only on the full directory; the compact archive supports the scoped ledger audit above. The pinned source bundle was compared against Git tree blob identities instead of trusting the recorded implementation receipt. [Machine-readable independent summary](results/v2_verified_summary.json), per-recipient decomposition (restricted research archive), [exploratory metrics](results/v2_mechanism_metrics.json).

The subsequently completed small study is an exploratory depth/propagation diagnostic, implemented separately as followup_depth.py (restricted research archive) with [frozen new scenes](methods/depth_manifest.json), not a repeat or expansion of the original confirmatory experiment. Compare post-block 47, 55 and 63 at the final decision position on eight new disjoint seeds (two per style, balanced roles); clean captures plus self/target/nuisance/antithetic arms at each location. Capture downstream clean/edited final-position vectors at later blocks and readout. For downstream state e and clean recipient r, donor d, measure the projection coefficient ((e−r)·(d−r))/||d−r||² and orthogonal residual norm. This distinguishes propagation along the clean donor difference from unrelated deviation. A final-block target swap must match donor full logits; it is a terminal algebraic control, not discovery. An increase at 55 relative to 47 indicates depth-dependent susceptibility; a failure of earlier edits to track clean donor states indicates retained context or nonlinear propagation, not a demonstrated particular pathway. Separate crossed action mappings or selective other-position interventions would be needed to distinguish semantic encoding from motor preference and narrow the context route.

13 qualification + 32 clean + 240 controls/interventions = 285 maximum attempted forwards; strict clean competence and parity gates; same native checkpoint/mount and original guard; 3600-second proposed kernel timeout. V2 measured approximately 490 s pre-first-forward plus ~1.005 s per steady call; indicative similar-platform runtime ~13–20 min, not guaranteed or charged-time evidence. The study is exploratory, not a second confirmatory hypothesis test. The original package was unarmed before its subsequently authorized run; no further GPU authorization or external release is implied. The CPU fake-engine test verifies the fixed schedule, eligibility stop and trajectory arithmetic, not authentic GPU execution.

## 5. Mechanistic interpretation and GGA implications

The six relevant portfolio directions below are a conceptual mapping of the owner's earlier taxonomy to SS1 H1–H11, not an assertion that the broader 13-category inventory is uniquely enumerated in the frozen detector documents. This experiment directly tests only a narrow subset.

| Direction | Relationship to study | Boundary / next discriminating evidence |
|---|---|---|
| Visual perception (H2 visual / H11) | Crossed fixed-role and absolute-position rivals; clean decision margins | Not an identified visual feature. Independent perception-only decoding or crossed action meanings would distinguish sensing from choice. |
| Semantic reasoning and decision quality (H11) | Directly tests steering competence and action-margin sensitivity | Does not establish general reasoning, mechanic inference or native game generality. |
| Action-native decision-making (H10) | Direct 255-way action readout; distinguish comparative margin from full legal choice | No demonstrated superiority to parsing or execution; compare independently matched live delivery later. |
| Temporal state representation (H2) | Not tested: one image and fixed previous-action string | Match final observation and vary meaningful ordered history, not today's static stimuli. |
| Predictive world modeling and planning (H7) | Not tested: static steering preference is not a future-state prediction | Matched-origin feasible alternatives and independently witnessed effects required. |
| Memory and knowledge transfer (H8) | Appearance holdout is limited within-task transfer, not memory | Relevant versus scrambled retrieval and new game families with equal context are separate tests. |

The system-side hypotheses (executed action attribution, control bandwidth, opening/recovery, inference latency, coaching/scheduling and adaptation) require their own observable witnesses and causal tests. The 13 versus 14/15 category accounting in prior taxonomies is not resolved by inventing a new canonical category list. The verified raw-ledger result identifies bounded local margin sensitivity and failure of single-position sufficiency in this synthetic task; it does not establish a competitive bottleneck, native recovery benefit, or generalizable reasoning circuit.

## 6. Limitations and decision policy

A valid positive outcome identifies local donor-consistent, control-specific sensitivity of one tested state under a whole-vector intervention. It cannot establish a naturally used relative-position feature, a minimal circuit, necessity, semantic representation independent of action, learned dynamics, causally optimal planning, or MNGS improvement. BF16-level norm matching is not manifold matching. A strong nuisance may encode genuine distance-dependent confidence. A weak or failed gate is informative about the tested setting or instrumentation, not a universal limitation of the model. A complete narrowly bounded small contrast weakens the scoped local hypothesis; heterogeneous/random-sensitive changes indicate nonspecificity; broad intervals are inconclusive.

The depth/propagation follow-up in §4.6 was subsequently authorized, executed and independently audited; results are reported below. Further selection remains evidence dependent. A technical interruption calls for diagnosis and a precise checkpoint/resumability audit, not automatic restart. Failed clean competence calls for analyzing the full errors and relevant rival cues before attempting more patches. A valid selective effect earns an independent semantics-versus-motor disentanglement question (e.g., crossed action mappings, subject to behavioral competence in both mappings), not a wider ungated layer sweep. Further GPU work requires separately authorized compute and a frozen protocol; protect Track A and the January 16 thesis deadline.

## References and reproducibility links

- Drex Max model: [publisher package](https://www.kaggle.com/models/nace-ai/drex-max/Transformers/v1/1), [Drex paper](https://arxiv.org/abs/2611.07854). Exact checkpoint identity is the observed authenticated mount and byte manifest, not the paper alone.
- Geiger et al., Causal Abstractions of Neural Networks, [arXiv:2106.02997](https://arxiv.org/abs/2106.02997).
- Zhang and Nanda, Towards Best Practices of Activation Patching in Language Models, [arXiv:2309.16042](https://arxiv.org/abs/2309.16042).
- Frozen SS1 scientific design (privately archived); mandatory Advisor corrections (privately archived).
- Expected exact experiment implementation (privately archived); independent evidence audit (restricted research archive); figure reproduction (restricted research archive).

Disclosure: this article contains original synthetic methods, derived scalar summaries and figures; no weights, game data, raw activations, logs or third-party notebook code are distributed.


## Unified evidence coverage and reproducible extension (24 December 2026)

[Evidence coverage](campaign_coverage.json)

**Figure. Existing evidence, not planned coverage or confirmed bottlenecks.** The 24/24 synthetic paired successes constrain the tested visual failure hypothesis; they do not establish real-game visual competence. The action-native decision result shows a selective margin shift without action transfer (0/48), not a recovered lost milestone. Semantic versus physical-key encoding remains unresolved; temporal, prediction and memory hypotheses remain untested in this evidence. Gemma and V21 have no corresponding qualified neural results here. A native 255-way head is not part of either text-generation interface; their serialization and delivery can nevertheless be diagnosed. No cell establishes a material limitation of native GGA progress.

The approved overnight DEV extension uses the existing unified diagnostic evidence contract, six independent origins per applicable category, four matched arms and at most 144 fresh screening requests per model prior to exact-input reuse. Four of six independently witnessed directional DEV outcomes route one candidate only; this is not significance or confirmation. At most two sites, six origins, two directions and five control arms (120 patched forwards) precede fresh confirmation. A valid native causal bottleneck still requires a controlled recovery of independently graded progress with witnessed applied actions. The executable CPU campaign controls (restricted research archive) validate assignments, conservatively reserve charged-time bounds and retain attempted/failed records; authentic model adapters, metering and owner authorization are separate prerequisites.

For the depth study, report the remaining full-action gap (\max_{j\ne d} z_j-z_d), not just a left/right pair margin; positive gap means the donor does not beat every competing action. The depth ledger reader (restricted research archive) enumerates all assigned arms and preserves missing values rather than manufacturing a result. The NPZ geometry utility (restricted research archive) independently audits all 135 retained files before decoding exact BF16 values. It reports DEV-direction alignment and same-label nuisance projection on the clean spatial displacement, by captured layer (held-out clean states only at 47 and readout). This geometry is exploratory and cannot establish semantic identity, necessity, neural pathway, or causality. The depth results, independently verified below, are now available; the separate V2 NPZ transfer remains outstanding. CPU synthetic tests validate arithmetic and control logic, not authentic model execution.

The public release excludes original model and notebook assets, game assets and private raw traces.


## Depth-dependent causal sensitivity and asymmetry reversal — completed exploratory experiment

The depth notebook (version 1) completed 285/285 forwards (13 qualification, 32 clean, 240 intervention/control) in 753.523742485 s notebook elapsed time; charged platform time is not inferred. The version-addressed output retrieval and status receipt identify /1. The unversioned source pull succeeded after the versioned source endpoint returned 403; the independently extracted 12 member source payload, owner arm cell and bootstrap exactly match the frozen package. This verifies content but is not an independent numeric Kaggle script-version ID. All 199 NPZ members matched ledger BF16 fingerprints and the local SHA256 inventory. ZIP integrity, model mount receipts, original 255-action menu, exact runtime topology, qualification parity, all 32 clean eligibility checks, 48 self replacements and 16 terminal target parity checks passed. All 48 random norm control pairs were within 5% (observed ratios 0.99978–1.00034). The auditor capture specification was corrected to distinguish the *pre-edit* capture at the patched layer from downstream post-edit states; no experiment rows or acceptance gates were changed. This is a completed exploratory study, not independent confirmatory inference.

![Depth effects and action transfer](figures/depth_results.svg)

**Figure.** Eight new independent origins, two reciprocal directions per origin. Bars/points are means; intervals are descriptive 95% seed-cluster bootstrap (10,000 resamples), not multiplicity-adjusted hypothesis tests. The target effect A, nuisance N, and average absolute antithetic norm-control effect U are measured in temperature-scaled log-odds. Full gap is best competitor minus donor across all 255 actions. A negative gap implies donor strictly exceeds its competitors. Endpoint swaps are positive controls.

| Block | A | N | U | A-N | A-U | Full gap after target | Target transfers |
|---|---:|---:|---:|---:|---:|---:|---:|
| 47 | 0.4453 | -0.1239 | 0.1472 | 0.5692 | 0.2982 | 8.0081 | 0/16 |
| 55 | 5.4988 | -1.3708 | 0.2227 | 6.8696 | 5.2761 | 2.9546 | 0/16 |
| 63 | 16.9069 | -1.7387 | 0.5770 | 18.6456 | 16.3299 | -7.4931 | 16/16 |

No self, nuisance or antithetic control transferred a donor action at any block. Block 55 moved the donor margin 12.35 times as much as 47 and closed about 65% of the mean clean full-action gap (8.4534 to 2.9546), still without transfer. At Block 63 all 16 target readout fingerprints matched the clean donor and the full centered logits met the frozen parity tolerance. This is expected endpoint sufficiency, not localization of an original feature or natural causal circuit.

The directional difference (left minus right) was +0.6118 at Block 47 (exploratory seed-cluster interval [0.4415, 0.7977]) but -2.3544 at Block 55 ([-2.8270, -1.8975]). Block 47's left-dominant pattern was reproduced on new scenes, whereas Block 55 exhibits right-dominant sensitivity. A uniform directional bias cannot account for these observations. Reciprocal endpoint shifts are equal by the arithmetic of reversing the same two clean margins, not evidence of symmetric internal computation.

![Downstream donor-aligned displacement](figures/depth_propagation.svg)

For paired clean recipient r, donor d and edited state e, report projection (e-r) dot (d-r) / ||d-r||², along with orthogonal residual and donor distance. Block 47 targets yield mean donor-aligned fractions 0.1351 at 55, 0.0202 at 63, and 0.0412 at readout; Block 55 targets yield 0.5100 at 63 and 0.4532 at readout. These are fractions of layer-local clean donor displacement, not fractions of information remaining; layer coordinate scales differ. Attenuation and directional reversal support depth-dependent contextual resistance but do not distinguish nonlinear transformation, distributed context, or a particular attention/MLP restoration mechanism. Block 63 intervention NPZ values were not saved (only fingerprints and logits), so its reported readout geometry is not independently reconstructed. No native applied action or progress recovery was measured.

[Evidence coverage](campaign_coverage.json)

**Native bottleneck status remains unestablished for all 39 expanded stock-agent/category cells.** Drex synthetic visual competence and action-native intervention sensitivity are bounded evidence. Semantic-vs-key, temporal state estimation, planning and memory transfer remain untested; Gemma and V21 require independent route/runtime qualification. The most informative next diagnostic is the frozen semantic-by-key contrast, with independent visual and direct-intent/physical-key contrasts where qualified; causal localization and fresh confirmation follow DEV selection, not before.

Machine-readable results: full independent depth audit (restricted research archive), [seed-level summarized effects](results/depth_summary.json). Auditor (restricted research archive), figure generator (restricted research archive). The original archive remains preserved by the owner; no raw model or activation bytes are redistributed.


Cross-depth interventions use different clean donor displacement magnitudes: mean target norms were 26.49, 80.47 and 251.65 at Blocks 47, 55 and 63. Magnitude-matched controls are within each site, not across sites. Therefore the 12.35-fold effect ratio is an observed whole-vector intervention comparison, not intrinsic per-unit causal gain; normalization across layer coordinate systems does not by itself establish an equivalent perturbation.

The first broader DEV module is now executable offline: frozen breadth manifest (restricted research archive), stock Drex runner (restricted research archive) and unarmed package builder (restricted research archive). It screens six independent origins each for three categories (visual target attenuation crossed with irrelevant decoration orientation, semantic objective crossed with physical control mapping, and explicit intended motion crossed with physical control mapping), four arms per origin, 72 assigned screening requests and 15 capture/identity parity qualification requests. Version 1 of the private Drex breadth notebook terminated with Kaggle ERROR during the checkpoint integrity scan at 1800.853 notebook elapsed seconds, before model loading and with zero recorded forward attempts or activation artifacts (owner-provided retrieval receipt; raw archive not independently transferred). This is an engineering interruption, not a negative scientific finding. The same frozen experiment may be attempted once more only with an explicit owner authorization. The exact same original synthetic inputs are reusable for separately qualified text agents, via stock observation/parser interface (restricted research archive); Gemma needs authentic stock runtime qualification and V21 needs actual actor payload, route and physical drain. Native evidence evaluator (restricted research archive) retains unknown outcomes for temporal, forecasting and memory contrasts without witnessed origins and controlled actual outcomes. [39-cell machine-readable status (expanded from the original 18)](campaign_coverage.json) distinguishes implemented CPU components from empirical evidence. The screening package's timeout is 2400 seconds; the 2700-second reservation is an allocation hold, not a measured platform charged-time hard bound. Owner authorization and the existing budget ledger preserve the held allocations without inventing overhead measurements. No automatic GPU launch is authorized.


### Paired directional reversal visualization

![Directional reversal](figures/depth_directional_reversal.svg)

The paired difference-in-directional-effect (Block 55 minus Block 47) is −2.9663 log-odds; descriptive seed-cluster bootstrap interval [−3.3225, −2.5868], eight independent origins. Individual origin pairs are shown to distinguish reversal from an aggregate-only artifact. These exploratory intervals do not constitute a multiplicity-adjusted confirmatory hypothesis test. Figure reproduction: depth_directional_figure.py (restricted research archive).


### New mechanistic result: aligned propagation versus orthogonal readout opposition

A whole-vector intervention can exert causal influence partly along the clean donor displacement and partly in another direction. At the final readout, define $\delta=d-r$ and $e-r=\alpha\delta+v_\perp$ where $\alpha=((e-r)^\top\delta)/\|\delta\|^2$. By definition $v_\perp^\top\delta=0$. It need not be orthogonal to the action readout vector $w=w_R-w_L$. Let $C=s[m(d)-m(r)]$ be the donor-directed clean contrast and $s$ the donor direction. Then, up to finite-precision readout arithmetic,

$$A = \alpha C + R,\qquad R=\frac{s\,w^\top v_\perp}{T}.$$

We computed $\alpha$ independently from each retained BF16 readout triplet (rechecking the saved NPZ fingerprints), recomputed $A$ and $C$ from the raw 255-action logits, and computed $R=A-\alpha C$. All 32 intermediate-site recipient identities and the independently reconstructed projection fractions agree with the earlier depth audit. All 16 clean main captures and 32 patched readout captures used here are already in the audited archive; no additional forwards were executed. Equal weight is assigned to the eight paired origins in each direction. Readout quantization/rounding is included in the residual; it is therefore an output-level arithmetic decomposition, not direct attribution to a separate component.

![Aligned and residual readout contributions](figures/readout_decomposition.svg)

| Block | Donor direction | Aligned contribution | Residual contribution | Observed total A |
|---|---|---:|---:|---:|
| 47 | Left | +0.7537 | −0.0025 | +0.7512 |
| 47 | Right | +0.5949 | −0.4555 | +0.1394 |
| 55 | Left | +6.3424 | −2.0208 | +4.3216 |
| 55 | Right | +8.7370 | −2.0609 | +6.6760 |

At Block 47, the right-donor residual opposes 76.6% of the mean aligned contribution while the left-donor mean residual is nearly zero. The left-minus-right difference decomposes into approximately +0.159 aligned and +0.453 residual log-odds. At Block 55 the left-minus-right difference is approximately −2.395 aligned and +0.040 residual. Thus the change in directional asymmetry is not explained by one depth-independent offset: right-specific opposing readout displacement characterizes the earlier site, but stronger right-aligned propagation characterizes the later site. These are explanatory, exploratory descriptive effects; neither their sampling uncertainty nor their natural causal necessity is established by this decomposition. The two vectors being Euclidean-orthogonal does not imply separate learned features or circuits.

**Next discriminating experiment.** In a witnessed native failure with matched correct and failed outcomes, qualify stock/capture and identity parity, then isolate the attention versus MLP residual contribution at an eligible boundary using frozen target/self/nuisance/random arms and matched decision context. Measure both readout-aligned and residual terms and the full action gap, with actual applied action and independently graded progress before making a recovery claim. Distributed unpatched context and normalization remain competing explanations. This is a candidate for evidence-dependent selection, not an authorized or completed follow-up.

Reproduction: decomposition code (restricted research archive), [32-recipient scalar results](results/readout_decomposition.json), interactive article (restricted research archive), web generator (restricted research archive). The interactive plot shows the actual per-recipient full-action gap before and after target swaps at three depths rather than a simulated interpolation. It requires no external network requests. The web companion uses derived results only.

### Full-action geometry: why a direction-consistent edit can still be insufficient

Using the already audited depth ledger, we recomputed all 48 clean/self/target comparisons across 255 outputs. At both intermediate sites the original clean action remained the strongest competing action in every target swap (16/16 at each site). At Block 55, the intended donor reached rank two in all 16 target edits, but never won. Thus absence of transfer at the measured edit is not caused by an unrelated third action taking over.

To distinguish a small displacement from an incompatible displacement direction, consider the *descriptive affine logit ray* $z(t)=z_c+t(z_p-z_c)$, where $t=0$ is the clean result and $t=1$ is the observed target patch. For each competitor $j\ne d$, strict donor victory requires $z_d(t)-z_j(t)>0$. Because each inequality is affine in $t$, their intersection gives an exact interval on $t\ge0$ for these recorded logits. This is **not** an activation dose-response experiment; extrapolation beyond $t=1$ may leave the reachable model-state distribution and cannot justify a stronger intervention or claim of recovery.

![Full-menu affine boundary analysis](figures/readout_boundary.svg)

| Block | Left donor: feasible / 8 | Right donor: feasible / 8 | Median entry (L / R, feasible only) |
|---|---:|---:|---:|
| 47 | 8/8 | 1/8 | 10.179 / 20.667 |
| 55 | 8/8 | 8/8 | 2.083 / 1.213 |
| 63 | 8/8 | 8/8 | 0.514 / 0.486 |

For seven Block 47 right-donor cases no nonnegative affine multiplier yields a strict donor victory: two fail even against the original action because the gap does not close; five have a competing-action constraint preventing a full-menu win even if the binary gap closes. The one feasible right-donor case enters only beyond factor 20.667 (and leaves the interval at 29). Block 55 has feasible entry intervals for both directions, with right-donor entry much closer to the measured edit. The observed direction-dependent geometry is stronger than a generic statement that the patch is too weak, while the **hypothesis** that upstream modifications can reproduce this logit ray remains untested. No new forwards, native failures, causal components, or performance recovery were measured. [Analysis code](methods/readout_boundary.py), [derived data](results/readout_boundary.json).

### Matched synthetic breadth: when the evaluator measures a different action

Both corrected screening runs completed. Drex executed 87/87 forwards (279.622 s notebook elapsed); Gemma executed 81 requests and 405/405 target-model forwards (163.792 s), including nine qualification requests. Each has 78 verified activation NPZ records. These are notebook elapsed times, not platform charges. Prior stopped attempts remain in the research history.

![Strict contract vs direction-only diagnostics](figures/breadth_comparison.svg)

| Synthetic diagnostic | Drex strict | Gemma strict | Gemma direction only (post hoc) |
|---|---:|---:|---:|
| Visual intake | 24/24 | 0/24 | 22/24 |
| Semantic decision | 24/24 | 0/24 | 18/24 |
| Explicit action intent | 24/24 | 0/24 | 24/24 |
| Total | 72/72 | 0/72 | 64/72 |

The strict primary outcome requires an open-ended one-step key hold. All 81 Gemma requests instead returned a parsed, valid left/right key tap; the strict classifier rejected the action form, not its direction. We retain the frozen zero score. A separate direction-only diagnostic shows that no general perceptual or semantic collapse follows from it. A tap is not a hold, and no execution or game progress was measured. Visual direction accuracy was 10/12 clear versus 12/12 degraded; these six origins do not establish a degradation-specific failure. Semantic direction accuracy was 12/12 with the standard mapping and 6/12 with reversed mapping: every reversed semantic proposal was left. Yet explicit intent was 24/24 including reversed mapping. This suggests a context-dependent semantic-to-action composition error, not demonstrated inability to remap a key or a localized neural failure.

![Gemma action-contract, remapping and representation dissociation](figures/gemma_breadth_dissociation.svg)

**Representation geometry.** For each origin, form a matched contrast $c_i$ from the balanced crossed conditions. Compare contrasts across the six origins using the mean of the 15 distinct pairwise cosines, $\frac{1}{15}\sum_{i<j} c_i^\top c_j/(\|c_i\|\|c_j\|)$. At Gemma Block 30, semantic mapping and meaning contrasts are aligned (+0.956, +0.936); the expected physical-direction contrast is not (−0.155), whereas the contrast labeled by the proposed key is +0.370. At Block 45 the corresponding mapping, expected-direction and proposed-direction values are +0.887, +0.041 and +0.406. In explicit-intent cases, expected physical-direction alignment is +0.941 at Block 30 and +0.919 at Block 45. Leave-one-origin-out sign consistency for the semantic expected direction at B30 is 0/6, versus 6/6 for the proposed key. These descriptive directions may reflect the wording, token position, or output bias; they do not establish a neural feature, its causal use, or the locus of a failure.

Drex readout-level mean normalized factorial interaction norms are 0.388 for semantic meaning × key mapping and 0.451 for explicit intent × key mapping. Pixel degradation contrast norm (0.081) exceeds nuisance decoration (0.027). These are within-model, geometry-only effects rather than cross-model comparisons or causal bottleneck evidence. The Gemma capture audit verified the original prompt position even though assisted generation appended a candidate suffix, and the first-token argmax agreed in all 78 captures; these logits concern language tokens, not physical-action margins.

A matched explicit-duration prompt intervention and tap control can distinguish output-format preference from inability to generate a sustained action; crossed semantic mapping controls can then test whether the direction deficit persists when the action contract is unambiguous. Neither result is assumed. Native applied actions, reset-matched recovery and independent grading remain necessary. Six of the original 18 combinations (six of 39 expanded cells) have independently checked synthetic screening; zero are established native performance bottlenecks. [Aggregate results](results/breadth_comparison.json) · [coverage](campaign_coverage.json).

### Cross-task action-direction projection (exploratory CPU reanalysis)

Using the exact already-audited Gemma breadth-screen ledger and the 72 screen activation records, for each block we construct a unit direction $w$ from the mean of six balanced explicit-intent right-minus-left contrasts, without using any semantic test record. For each of the six separate semantic origins, score the four crossed states as $w^\top h$. The right-required shift compares the reversed mapping state with its normal mapping counterpart at fixed required physical key. The normal and reversed right-minus-left contrasts compare required right with required left within the respective mapping.

| Block | Right-required shift, reversed − normal | Negative shifts / 6 | Normal R−L | Reversed R−L |
|---|---:|---:|---:|---:|
| 15 | +0.252 | 2/6 | −0.511 | −0.015 |
| 30 | +1.168 | 2/6 | +0.044 | −0.069 |
| 45 | −3.229 | 6/6 | +3.053 | −0.072 |

At Block 45 all six right-required reversed-map failures shift downward along this independently constructed category direction. The reversed right-minus-left contrast differs by meaning assignment (−2.712 versus +2.567; three origins per group), and left-required shifts are heterogeneous. This rules out interpreting the projection as a uniform, context-independent action decoder. The result is exploratory after observing the synthetic behavioral failure; it is neither a calibrated logit margin nor proof of causal action computation. The original strict hold endpoint is unchanged. No new forward passes or native game measurements were made. [Derived data](results/gemma_cross_task_axis.json) · [analysis code](methods/analyze_gemma_cross_task_axis.py).


## Consolidated interpretation: state, decision and environment

The two agents illustrate different failures of the inference that represented information determines action. Drex supplies a causal manipulation of a specific intermediate state, while Gemma supplies controlled behavior and observational geometry. Do not combine their evidence into a single mechanism or a cross-agent leaderboard result.

For temperature-scaled logits $u=z/T$, the binary contrast is $m=u_R-u_L$; the full-action donor gap is $g_d=u_d-\max_{j\ne d}u_j$. The donor wins strictly only when $g_d>0$. A change in $m$ need not cross that boundary. Intermediate Drex edits establish synthetic causal sensitivity with target/nuisance/random controls; terminal readout-state interchange is an endpoint sufficiency control. Neither establishes a feature's natural causal necessity. The affine ray is an output-level counterfactual calculation, not a neural dose-response measurement. Causal necessity in native gameplay and controlled recovery would require matched actual environment states, verified applied actions and an independently graded native outcome. Generalization would require protected independent origins.

### Robustness of the Gemma cross-task projection

For block $l$, define $\delta_{i,l}=\bar h_{i,l,R}-\bar h_{i,l,L}$ on explicit-intent origins and $w_l=\bar\delta_l/\|\bar\delta_l\|_2$. The six separate semantic origins were not used to construct this axis. Compare states requiring the same physical key under the two semantic mappings: $\Delta_{i,l}=w_l^\top(h_{i,l,\text{reversed,right}}-h_{i,l,\text{normal,right}})$. This projection is not a probability or a logit margin.

![Origin-level cross-task alignment and assignment dependence](figures/gemma_mapping_geometry.svg)

| Block | Minimum shift | Maximum shift | Negative / 6 | Leave-one-origin-out mean range |
|---|---:|---:|---:|---:|
| 15 | −0.031 | +1.528 | 2 | [−0.003, +0.308] |
| 30 | −0.265 | +2.819 | 2 | [+0.837, +1.454] |
| 45 | −5.176 | −0.303 | 6 | [−3.814, −2.840] |

At B45 the mean remains negative after omitting any one origin. The reversed R−L separation differs in sign across the two three-origin meaning-assignment groups, so the projection cannot be interpreted as a universal direction decoder. This is a robustness check **on the same observed DEV cases**, not an independent replication, confidence interval, multiplicity-adjusted test or causal result. Mapping-composition failure is a candidate explanation; lexical and positional covariation, generation behavior and distributed context remain alternatives. Only matched neural interventions with causal controls and action-level outcomes can decide among them.

For the primary Drex confirmation, the 24 seed clusters, not the 48 directional patches, are the inferential units; the two directed specificity contrasts and the style-stratified bootstrap are defined in Section 3. The depth diagnostic has eight new paired origins and is exploratory. The Gemma geometric results use six origins for the explicit-intent direction and six separate semantic origins; the choice to analyze this contrast was post hoc. No interval in this article estimates population generalization to all games.

### Expanded cumulative evidence coverage (13 × 3)

| Candidate | Drex | Gemma | V21 |
|---|---|---|---|
| Visual perception | Synthetic 24/24 | 0/24 hold; 22/24 direction | Untested |
| Temporal state estimation | Owner-reported run; raw pending | Untested | Untested |
| Semantic reasoning / decision | Synthetic 24/24 | 0/24 hold; 18/24 direction | Untested |
| Action reach / bandwidth | Untested | Untested | Untested |
| Action delivery integrity | Untested | Untested | Untested |
| Causal action-effect credit | Untested | Untested | Untested |
| Critical-path latency / resources | Untested | Untested | Untested |
| Coaching / scheduling | N/A (stock) | N/A (stock) | N/A (stock) |
| Action-conditional planning | Owner-reported run; raw pending | Untested | Untested |
| Opening, stalls, recovery | Untested | Untested | Untested |
| Memory / sequence transfer | Owner-reported run; raw pending | Untested | Untested |
| Exploration / adaptation | Untested | Untested | Untested |
| Action-native decision policy | Screen + synthetic causal response | 0/24 hold; 24/24 direction | Untested |

Six of 39 cells have independently verified synthetic screening evidence; three stock coaching/scheduling cells are not applicable **under the specified stock contract** (the separate forced-generalist configuration remains conditional). Thirty other applicable cells have no independent empirical result in this consolidation. No native bottleneck, native causal necessity or independently validated native performance recovery is established. A qualification failure is not a scientific rejection. The four-level distinction is observational evidence → synthetic intervention sensitivity/sufficiency → native causal necessity → independently validated recovery.

The owner reports completion and retrieval/audit PASS for newer Drex context and Gemma matched-neural notebooks, plus V21 cold-start ERROR. Their raw artifacts are not in the independently available evidence set. No new effect, forward count, qualification outcome, or exact V21 failure cause is inferred. All new GPU execution is suspended. [39-cell evidence matrix](campaign_coverage.json).

### Reproduction of the consolidation figure

From the public repository root (Python 3, NumPy, Matplotlib):

```sh
sha256sum -c SHA256SUMS
python methods/consolidation_figure.py results/gemma_cross_task_axis.json /tmp/gemma_mapping_geometry.svg /tmp/gemma_mapping_robustness.json
```

[Per-origin source statistics](results/gemma_cross_task_axis.json), [robustness summary](results/gemma_mapping_robustness.json), [source](methods/consolidation_figure.py). The public files reproduce the derived charts; the independently authorized raw evidence is needed for end-to-end artifact and numerical audit. Original raw data remain restricted. This consolidation used existing results only, with no new model forward, training, or game evaluation.
