# From representation to action: interventions and context-dependent decisions in Drex Max V3 and Gemma 4

Ahmad Zulfikar Alwani — Independent research on generalist game agents. [Interactive article](index.html) · [Research history and reproducibility](HISTORY.md)

## Abstract

In game agents, representing an action, changing its decision margin, and changing the selected action are distinct empirical claims. We investigate these distinctions with controlled synthetic tasks in two authentic Generalist Gaming Agent (GGA) baselines. A frozen spatial activation-replacement study in Drex Max V3 selected Block 47 among three tested sites and confirmed a direction-signed margin effect on 24 held-out origins (target-minus-nuisance contrast 0.600 temperature-scaled log-odds, 95% within-design interval [0.556, 0.645]); none of 48 donor replacements transferred the action. A separate depth diagnostic found reversed directional asymmetry at Block 55. A frozen visual-derived edit transferred 24/24 actions at terminal Block 63 across semantic mapping and explicit-action tasks, but 0/24 at Block 55. In additional competent two-tick and supplied-rule tasks, terminal edits transferred 24/24 actions versus 0/48 orthogonal controls. Under a schema-focused prompt, all 48 fresh Gemma 4 DEV proposals were holds, while reversed relational direction remained correct in 6/12. Earlier distinct DEV proposals were taps; the between-cohort contrast does not estimate an isolated schema effect. At Block 45, an explicit-intent-derived projection decreased in all six reversed-right failures, but correct-donor edits at Blocks 30 and 45 rescued none of six selected recipients at either site. The evidence distinguishes intermediate causal sensitivity, synthetic action-selection sufficiency and a negative rescue result. It does not establish a natural circuit or native performance bottleneck.

## 1. Research question

What distinguishes an agent that represents a task-relevant action from an agent whose internal computation can be made to select that action? Three related questions motivate the experiments:

1. **Sensitivity:** does an edit change the evidence favoring a particular action, and how does that influence propagate through depth?
2. **Sufficiency:** when an intermediate state or a task-derived direction is changed, does the *full selected action* change under matched controls?
3. **Recovery:** in a reproducible incorrect decision, can a matched correct-action state restore the required action rather than simply disrupt the output?

The first two questions can be studied with controlled synthetic stimuli and interventions. The third requires an explicit failed recipient, a correct donor and appropriate controls. Establishing a genuine GGA bottleneck additionally requires native trajectories, verified applied actions and independently measured game progress. We do not infer that latter claim from any synthetic score.

The contribution is model- and task-specific, rather than a new intervention method. [Zhang and Nanda (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html) show that patching metrics and corruption choices affect localization; our paired nuisance, absolute random-response contrast and full-menu argmax address these choices. [Geiger et al. (NeurIPS 2021)](https://proceedings.neurips.cc/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html) use interchange interventions to test causal abstractions; we test selected interventions, not alignment with a complete abstraction. [Rimsky et al. (ACL 2024)](https://aclanthology.org/2024.acl-long.828/) establish contrastive activation addition; applying a visual-derived mean difference across tasks tests transfer of action control, not a new steering algorithm.

## 2. Decision architecture and measurement

Drex Max V3 uses the original [Nace AI decision model](https://www.kaggle.com/models/nace-ai/drex-max/Transformers/v1/1) interface with a screenshot, brief, controls, previous issued action and a 255-option question. The source/config-defined 27B hybrid Qwen backbone has 64 decoder blocks, 48 Gated DeltaNet and 16 full-attention blocks, plus a 27-block vision encoder. A bias-free linear readout maps a normalized 5,120-dimensional decision state to the 255 enumerated action logits (not a guarantee that every option is legal or executable in every game state). We intervene on the final decision position at a specified zero-based post-block boundary. This does not identify an attention head or distinguish attention from the MLP.

![Drex decision architecture and intervention boundary](figures/architecture.svg)

Let $x$ denote the raw post-block residual at the patched position, $h$ the downstream normalized readout state, and $W$ the fixed readout matrix. An edit of $x$ is not in general an identical edit of $h$. With fixed $T=1.0087417621345625>0$,

$$z=Wh,\qquad p(a\mid h)=\frac{\exp(z_a/T)}{\sum_b\exp(z_b/T)}.$$

For right and left hold actions (indices 4 and 3), the temperature-scaled log-odds are

$$m(h)=\log\frac{p(R\mid h)}{p(L\mid h)}=\frac{(w_R-w_L)^\top h}{T}.$$

A directed margin shift is not action transfer. For donor $d$, define its signed winning advantage $g_d=z_d/T-\max_{j\ne d}(z_j/T)$. The donor strictly beats all competing logits when $g_d>0$. At a tie ($g_d=0$), the stock first-index argmax may select the donor, but this is not a strict win. The interactive figure uses the equivalent **competitor-minus-donor gap** $-g_d$, for which a negative value means a donor win. Both use all 255 outputs, not only the binary comparison.

Gemma 4 instead generates an action proposal through its stock multimodal instruction-following and parsing interface. In the authentic [Gemma 4 collection](https://www.kaggle.com/models/google/gemma-4), the tested model uses a 60-block language decoder; the captured post-block state has 5,376 dimensions. Prefill token logits are not the probability of a complete physical action. We therefore separate the required action form (a sustained hold or another schema) from the physical key and evaluate the parsed proposal. Neural interventions replace one prefill-position state and then allow generation to proceed. A Gemma proposal and a Drex argmax are different observables; comparing their synthetic rates does not rank native agents.

## 3. Experimental design

### 3.1 Frozen spatial intervention and held-out analysis

The primary Drex experiment uses original crossed 640×480 RGB scenes. A filled player and outlined goal specify left/right steering; decoration is fixed within an origin. A moving object at $a-d$ versus $a+d$ generates the counterfactual target. The same object shifted from the recipient toward $a-3d$ or $a+3d$ provides a same-label nuisance donor with equal pixel displacement $2d$. Player and goal fixed-role configurations and multiple anchors prevent a single absolute-coordinate threshold from solving the full crossed task. The action label and relative direction still co-vary; a particular comparator circuit is not identified. The frozen simple baselines make this distinction concrete: on 48 confirmation images, the DEV-fitted player-x and goal-x thresholds each made 20 errors, as did the goal-center heuristic; always-left, always-right and nearest-to-center direction each made 24. Opposite labels occurred at identical absolute coordinates. These are error counts on the fixed synthetic design, not native accuracy estimates (restricted primary evidence, `baselines.json`).

![Crossed synthetic stimuli and equal-displacement nuisance](figures/stimulus_geometry.svg)

Eight DEV origins (101–108) and 24 confirmation origins (201–224) are fixed. Localization uses only DEV 101–104 at Blocks 15, 31, 47; select the highest mean target-minus-nuisance effect with both donor directions positive (predeclared tie rule prioritizes Block 31 within 0.02, otherwise earlier site). Independently validate on DEV 105–108 and freeze the winner before confirmation. Original-path parity, self-patching and endpoint readout interchange qualify the instrumentation.

For recipient $r$ in origin $i$, let $s_r\in\{-1,1\}$ be the donor direction, and subscripts $s,t,n,+,-$ denote self, target, nuisance, and two antithetic magnitude-matched random edits. Define

$$A_{ir}=s_r(m_t-m_s),\qquad N_{ir}=s_r(m_n-m_s),$$
$$U_{ir}=\frac{|m_+-m_s|+|m_--m_s|}{2},$$
$$D_i=\frac12\sum_r(A_{ir}-N_{ir}),\qquad Q_i=\frac12\sum_r(A_{ir}-U_{ir}).$$

The random absolute responses are averaged to avoid hiding disruption by cancellation. $D$ tests visual-label specificity; $Q$ tests specificity against matched perturbation magnitude. Full-action transfer has a separate frozen gate. The unit is the origin, not the two correlated directions. The frozen bootstrap uses 10,000 PCG64 resamples (seed 90701), stratified by four styles with six clusters per stratum and equal style weights. The intervals describe conditional within-design resampling variability under this fixed set of styles and origins; they are not calibrated confidence intervals over a population of GGA games.

Eligibility: DEV sign-correct pairs ≥6/8 and argmax-correct pairs ≥4/8, with a valid pair in each role; confirmation sign-correct pairs ≥18/24, full argmax-correct pairs ≥12/24, and outward sign accuracy ≥36/48 with specified role minima. The confirmatory margin gate requires mean $D\ge0.20$, positive lower intervals for $D$ and $Q$, positive directional $A,D$, positive role and leave-one-style-out $D$, and no excess unrelated winners. Full action transfer also requires positive paired flip contrasts against nuisance and random controls with positive lower intervals. The exact manifests and frozen implementation, not any later analysis, define the original gates. See [analysis](methods/analysis.py), [DEV manifest](methods/dev_manifest.json), and [confirmation manifest](methods/confirmation_manifest.json).

### 3.2 Depth, context and intervention direction

A distinct exploratory depth diagnostic uses eight fresh matched origins, both reciprocal recipients and five matched intervention arms at each of Blocks 47, 55 and 63. It measures full logits, projected activation propagation and the decision gap. Terminal interchange is an endpoint control; it is not natural localization.

A separate context experiment has six fresh origins per category: ordered visual history (brake opposite movement), explicit two-tick action rules versus supplied final outcomes, and relevant, irrelevant or reversed supplied rules. The ordered and rule conditions have defined required actions. Identical duplicate frames explicitly admit either key, and an irrelevant note does not specify a rule. The reversed-rule prompt specifies the opposite of the original reference. Consequently reference matches in these control arms are not accuracy scores on independently well-defined problems.

The context experiment conditionally applies a frozen direction at B63 only if all 12 specified clean recipient decisions in a category are correct. Let $w$ be the unit direction and $a>0$ its fixed scale, $y$ the correct physical direction, and $u$ a seeded unit vector orthogonal to $w$. The four edits of the raw recipient residual $x$ are

$$x\pm ya w,\qquad x\pm a u.$$

The minus task-axis edit is *against* the correct direction; plus is *along*. BF16-rounded edit norms must match within the preset 5% ratio. Specificity for an individual recipient is

$$S=y\left[\frac{m_{\perp+}+m_{\perp-}}{2}-m_{\mathrm{against}}\right].$$

Here $S$ uses the signed mean of the two orthogonal responses, unlike $Q$ which compares absolute random disruption; opposing orthogonal changes can cancel in $S$. Average reciprocal recipients within each of six origins before reporting mean $S$. The frozen source-axis bytes, original visual DEV derivation, and actual norm/projection witnesses were independently audited. The tested axis is an intervention, not proof of natural causal necessity or a learned dynamics circuit.

### 3.3 Gemma behavioral and neural diagnostics

The initial breadth screen uses six independent origins for each of visual attenuation, crossed semantic mapping, and explicit intent/physical-key mapping, with four cases per origin. Retain strict action-form correctness and a separately labeled post-hoc direction-only score.

For exploratory representation analysis, let $\delta_{i,l}=\bar h_{i,l,R}-\bar h_{i,l,L}$ be the balanced right-minus-left explicit-intent contrast at block $l$. Construct $w_l=\bar\delta_l/\|\bar\delta_l\|_2$ from six explicit-intent origins only. On six distinct semantic origins compare the projections for the same required physical key under reversed versus standard mappings:

$$\Delta_{i,l}=w_l^\top(h_{i,l,\mathrm{reversed,right}}-h_{i,l,\mathrm{normal,right}}).$$

This is a direction in activation space, not a calibrated decoder or action probability. The choice to analyze it follows the observed DEV failure. Unlike the primary Drex confirmation, this is exploratory.

A subsequent Gemma neural experiment selects six previously witnessed wrong-left, required-right semantic recipients from an earlier schema-relational DEV study. Re-run plain, capture and identity-patch parity; require exact input signature match, reproducible wrong-left valid hold, correct explicit-right donor and correct explicit-left control. Only if at least four origins qualify, intervene at Blocks 30 and 45. For recipient $r$, right donor $d$ and left control $c$, compare donor replacement $d$, a norm-matched control $r+\|d-r\|(c-r)/\|c-r\|$, and two antithetic norm-matched orthogonal displacements to $d-r$. Evaluate full parsed action form and direction; each origin and site contributes four correlated arms. The earlier schema-relational source-selection ledger was recovered and independently audited; the matched recipient/donor/control manifest and input signatures were reconstructed exactly. The later test re-witnessed the frozen selected inputs. This remains a selected DEV rescue test, not independent confirmation.

## 4. Results

### 4.1 Drex: a change in action margin without a change in selected action

All 24 held-out origin pairs and all 48 outward margins met the clean competence criteria. The independently recomputed DEV specificity scores select Block 47 and agree with the frozen site.

| Site | DEV mean D | Left-donor D | Right-donor D | Eligible |
|---|---:|---:|---:|---|
| 15 | −0.0465 | ≈0 | −0.0929 | No |
| 31 | 0.0077 | 0.0155 | 0 | No |
| 47 | 0.5886 | 1.1153 | 0.0620 | Yes |

Independent DEV validation yielded D=0.5499 with both directions positive. Held-out ledger-level specificity:

| Contrast | Mean | 95% stratified interval |
|---|---:|---:|
| D target minus nuisance | 0.6002 | [0.5563, 0.6454] |
| Q target minus random disruption | 0.2749 | [0.2323, 0.3156] |
| Donor flip minus nuisance | 0 | [0, 0] |
| Donor flip minus random | 0 | [0, 0] |

![Origin-level held-out contrast and intervals](figures/v2_confirmation_contrasts.svg)

No target replacement transferred a full action (0/48). The original recipient remained the winner. The ledger-level prespecified margin gate passed, whereas the full-action gate failed. The confirmatory verdict is a local donor-consistent control-specific margin effect, not full-action transfer.

The direction breakdown was exploratory: left donor effect $A=0.780$ and $Q=+0.627329$, right donor $A=0.114$ and $Q=-0.077448$. Equal reciprocal target displacement norms rule out difference in absolute edit magnitude as the explanation of this asymmetry. The aggregate positive specificity is not evidence of equally strong specificity in both directions.

### 4.2 Depth and geometric resistance

Across eight fresh origins, mean $A$ rose from 0.445 at B47 to 5.499 at B55. Transfers were 0/16, 0/16, and 16/16 at B47, B55 and B63. The left-minus-right contrast changed from +0.612 to −2.354; the paired change was −2.966 log-odds, exploratory seed-cluster interval [−3.323, −2.587].

![Directional reversal across fresh paired origins](figures/depth_directional_reversal.svg)

To explain the output-level difference, let $r,d,e$ be recipient, donor and edited readout vectors and $\delta=d-r$. Decompose

$$e-r=\alpha\delta+v_\perp,\qquad \alpha=\frac{(e-r)^\top\delta}{\|\delta\|^2},\qquad v_\perp^\top\delta=0.$$

For donor-signed clean contrast $C=s[m(d)-m(r)]$, the linear-readout identity is $A=\alpha C+R$, where $R=s(w_R-w_L)^\top v_\perp/T$ up to finite-precision arithmetic. The audited projection means at B47 and B55 were 0.041 and 0.453. This is alignment, not proportion of task information transferred. The numerical residual is computed as $R=A-\alpha C$ and includes finite-precision arithmetic. The clean/self and readout-parity checks are prerequisites for this interpretation.

| Block | Donor | Aligned contribution | Residual | Observed A |
|---|---|---:|---:|---:|
| 47 | Left | +0.754 | −0.002 | +0.751 |
| 47 | Right | +0.595 | −0.455 | +0.139 |
| 55 | Left | +6.342 | −2.021 | +4.322 |
| 55 | Right | +8.737 | −2.061 | +6.676 |

![Aligned and residual readout contributions](figures/readout_decomposition.svg)

The residual opposes much of the right-donor aligned contribution at B47; B55 has similar residual opposition in both directions, but a larger right-aligned contribution. Thus one fixed offset cannot explain the observed reversal. Orthogonality to the donor displacement does not imply orthogonality to the action readout. The decomposition is not attribution to a unique head, MLP or feature. Different cross-layer edit norms also prevent interpretation as intrinsic per-unit propagation gain.

A separate descriptive full-menu calculation considers $z(t)=z_c+t(z_p-z_c)$ and intersects the affine inequalities $z_d(t)>z_j(t)$ for all $j\ne d$ at $t\ge0$. This gives the feasible strict donor-winning interval for the recorded logit ray. Only 1/8 right-donor B47 rays are feasible versus 8/8 left; B55 both are 8/8, with median viable entry 2.083 left and 1.213 right. At the observed edit $t=1$, the original recipient still wins at both sites. Extrapolations beyond $t=1$ are not executed model interventions. [Full-menu data](results/readout_boundary.json).

![Observed full-menu affine geometry](figures/readout_boundary.svg)

### 4.3 Drex: the difference between visible history, explicit dynamics and supplied context

Drex scored 72/72 on the frozen strict hold endpoint across the first three categories. The fresh context experiment then tested visual history, explicit dynamics and supplied rules. All 96 B63 patch norms and projections were independently reconstructed from the frozen direction and captured recipient state (maximum absolute numerical difference 1.14e−13); these corroborate logged metrics rather than retaining bytes of every applied patch.

![Fresh context diagnostic and conditional B63 transfer](figures/drex_context_results.svg)

The ordered braking condition was correct in only 1/12 cases. In the other 11 it chose the movement direction, not the requested opposite. No origin passed both directions; the temporal intervention branch was correctly not executed. Identical duplicate panels yielded six matches to the balanced original reference labels, but either key was permitted; this is not evidence of temporal accuracy at chance. The outcome supports a synthetic directional-response failure under an explicit visual-history instruction. Failure to compare frames, interpreting the frame order incorrectly, or applying a steering prior instead of the braking instruction remain alternatives. It is not a diagnosis of native temporal aliasing.

Drex selected the optimal action in all 12 text-specified two-tick rule cases and all 12 cases given the final outcomes (mean regret 0 in both). This establishes finite task competence, not learning native dynamics or performing long-horizon search. Relevant supplied rules yielded 12/12 original-reference matches; irrelevant notes yielded six, while reversed rules yielded 0/12 original-reference matches and all 12 followed the reversed supplied rule. These controls do not show persistent memory or sequence transfer. They show that explicitly supplying a rule changes the decision and that reversed rules change it predictably.

| Competent category | Against-axis opposite action | Along-axis correct action | Orthogonal opposite action | Mean S (6 origins) |
|---|---:|---:|---:|---:|
| Two-tick rule | 12/12 | 12/12 | 0/24 | 15.435 |
| Relevant supplied rule | 12/12 | 12/12 | 0/24 | 19.548 |

All six origin means were positive in each routed category. The B63 direction was frozen before the context experiment. These controlled results establish action-level sufficiency of that terminal edit on tested competent states and discriminate it from magnitude-matched orthogonal disruption. They do not explain why native planning or memory succeeds or fails, and do not demonstrate recovery of a failed native action.

### 4.3.1 Cross-task control by a frozen visual direction

A separate, fresh causal experiment tested whether a direction estimated from visual DEV states generalized across task meanings. The source axis was independently reconstructed from 24 visual DEV captures (six paired origins) at both sites, with maximum unit-component error $2.78\times10^{-17}$. The subsequent context experiment reused the exact axis and parent bundle.

For each site and task family, six fresh origins supplied two reciprocal recipients; all 24 clean decisions were correct. For clean direction sign $y\in\{-1,+1\}$ and right-minus-left margin $m$, specificity is $S=y[(m_{\perp+}+m_{\perp-})/2-m_{\rm against}]$, averaged first over the two reciprocal recipients of each origin. The along-minus-against contrast is a separate endpoint.

| Task | Site | Mean specificity | Opposite action (against axis) | Orthogonal transfer |
|---|---:|---:|---:|---:|
| Semantic mapping | 55 | 4.353 | 0/12 | 0/24 |
| Explicit action intent | 55 | 4.453 | 0/12 | 0/24 |
| Semantic mapping | 63 | 17.810 | 12/12 | 0/24 |
| Explicit action intent | 63 | 18.492 | 12/12 | 0/24 |

Every origin mean was positive at each site in each task. The controls distinguish directional sufficiency from equal-magnitude disruption; B55 changes margins without transferring the action, while B63 transfers the action in every tested recipient. This generalizes the depth dissociation across controlled task families, without establishing that the axis is naturally necessary or that semantic computation itself is localized at B63. [Origin-level data](results/drex_cross_task_axis.json).

### 4.4 Gemma: action form and semantic mapping are distinct

All 72 strict hold cases failed because proposals were taps rather than holds. Post-hoc direction-only performance was 64/72: visual 22/24, semantic 18/24, and explicit intent 24/24. In the semantic subset normal mapping was 12/12, reversed mapping 6/12, with all reversed proposals left. The strict endpoint is valid; it does not establish three independent neural deficits. Direction-only rescoring does not repair the primary endpoint.

![Strict and direction-only behavioral results](figures/breadth_comparison.svg)

The duration/mapping follow-up separated the two defects with six origins per module. Stock duration prompts yielded six correct-direction taps, no holds; explicit hold wording yielded six other-form outputs, no strict rescue. The explicit tap control was 6/6 correct. Across relational normal mappings 11/12 directions were correct; reversed mappings were 6/12, with all 12 proposals left. Explicit directions were correct in all 24 matched cases. Thus direction collapse was conditional on relational remapping, not a generic inability to emit right.

Under a schema-focused prompt, all 48 fresh DEV proposals were holds, while reversed relational direction remained correct in 6/12. Earlier distinct DEV proposals were taps; the between-cohort contrast does not estimate an isolated schema effect. The schema cohort yielded 42/48 strict correct actions: explicit conditions 24/24, relational normal 12/12, relational reversed 6/12. Every reversed required-right error remained a left hold. This is a **behavioral prompt intervention**, not a neural rescue or independent estimate of native recovery. Six same-scene wrong-left recipients with corresponding correct explicit donors and controls were selected from this ledger. The later matched-neural manifest was independently reconstructed exactly, including all input signatures and activation hashes. [Duration and schema results](results/gemma_duration_schema.json).

![Cross-task Drex direction specificity and transfer; Gemma direction accuracy in duration and schema DEV cohorts](figures/final_transfer_synthesis.svg)

Panel A: points are six origin means per task and site; horizontal marks are their means, and labels give directed recipient action transfers. Panel B: direction accuracy in distinct six-origin duration and schema DEV cohorts. All 48 schema-cohort proposals were holds, yet reversed relational direction was correct in 6/12. This is not a paired comparison or an isolated causal estimate of the schema effect.

At B30, the mean pairwise cosine of within-origin semantic mapping contrasts was +0.956 versus −0.155 for intended physical direction; explicit intent direction was +0.941. At B45 the corresponding values were +0.887, +0.041, +0.919. Such representational alignment is observational. Lexical and positional covariation and the rest of the generated action context remain potential explanations.

The strongest descriptive separation occurred at B45, where the required-right projection fell in every reversed failure. The six semantic origins did not contribute to the explicit-intent axis. For required right, the reversed-minus-normal projection shift was +0.252 at B15, +1.168 at B30, and −3.229 at B45; at B45 all six shifts were negative. Leave-one-origin-out means at B45 span [−3.814, −2.840], a descriptive robustness range, not a confidence interval. Reversed R−L contrast differs by meaning-assignment group (−2.712 versus +2.567, three origins each), inconsistent with interpreting the projection as a uniform decoder.

![Per-origin mapping shifts and assignment dependence](figures/gemma_mapping_geometry.svg)

### 4.5 Gemma: a matched correct-state donor does not rescue the failure

The matched neural DEV experiment re-qualified all six previously selected wrong-left, required-right recipients: identity parity passed, inputs matched frozen signatures, and both explicit donors gave their required valid hold. The 48 intervention requests tested the same six selected origins at both sites; requested and applied patch values were independently reconstructed and checked.

![Actual outcome distributions for each site and arm](figures/gemma_matched_rescue.svg)

| Post-block | Right donor strict rescue | Left matched control | Orthogonal + | Orthogonal − |
|---|---:|---:|---:|---:|
| 30 | 0/6 | 0/6 | 0/6 | 0/6 |
| 45 | 0/6 | 0/6 | 0/6 | 0/6 |

At both sites, every right-donor replacement still produced the wrong left hold. The matched left control also produced left in all cases. Orthogonal arms sometimes changed the output form: five of the twelve B30 orthogonal controls produced another form, and all twelve B45 orthogonal controls produced another form, but none produced the required right hold. These are not rescues. The negative result is stronger than an unqualified patch failure because retained numerical evidence verifies the requested vectors, BF16-applied vectors, matching and localization witnesses. It rules out **sufficiency of these particular single-position matched donor edits on these six chosen cases**. It does not show that relevant information is absent, that Block 30 or 45 is unimportant, or that distributed, multi-position or different intervention mechanisms cannot recover the behavior. No independent causal confirmation or native failure recovery follows.

## 5. Discussion: what transfers, and what does not?

Drex's intermediate swaps altered margin without action transfer; its terminal interchange and terminal direction edits changed the selected action under explicit synthetic controls. Gemma's geometry correlates with a semantic mapping failure, but the matched donor did not rescue it. These are related observations of the distinction between representation and control, obtained with different decision interfaces and patch designs. They are **not** a matched architectural comparison proving one agent more robust or intelligent than the other.

In Drex, the measured downstream readout displacement has both a donor-aligned and an opposing residual component, permitting an output-level explanation of directional resistance. In Gemma, the same inference cannot be made from prefill token logits because generated actions are multi-step outputs. The failed edit may leave other task-relevant positions and subsequent generation computation unchanged; lexical/positional effects, distributed context, a left response prior and generation semantics remain competing explanations. [Ravichander et al. (EACL 2021)](https://aclanthology.org/2021.eacl-main.295/) distinguish probe accuracy from task relevance, while [Elazar et al. (TACL 2021)](https://aclanthology.org/2021.tacl-1.10/) use amnesic counterfactuals to test behavioral use. Gemma’s geometric association and negative rescue illustrate why decoding and intervention sufficiency must remain separate.

The context screen also separates an apparently simple temporal-direction failure from competence on explicit symbolic rules and supplied context. The latter edit success is not performance recovery: all edited recipients were already competent, and the against-axis manipulation deliberately reverses their correct decision. [Hilton et al. (Distill 2020)](https://distill.pub/2020/understanding-rl-vision/) study actual CoinRun failures with feature attribution and model edits tested against outcomes. The missing link here is analogous native evidence: a witnessed failed trajectory, matched environment states, verified applied actions and independent outcome grading. A causal sufficiency result on selected synthetic inputs cannot establish natural causal necessity or a native performance bottleneck.

## 6. Limitations and evidence coverage

In the 13-category stock-agent taxonomy, nine of 39 cells have independently audited synthetic screening evidence (all six neural-focused categories for Drex; three for Gemma). Three coaching/scheduling cells are outside the specified stock configuration; the separate forced-generalist contract is not assessed. Twenty-seven other applicable cells have no independently verified screen. **No native performance bottleneck, causal necessity claim, or independently validated native improvement is established.** See the [complete coverage record](campaign_coverage.json).

The formerly missing initial Drex NPZ, cross-task-axis, Gemma duration/mapping and schema-relational data have now been transferred and independently reconciled. The model identities and package bindings pass within the available evidence; the full Gemma weight digest remains unavailable. Two V21 GPU qualifications failed before model startup (combined mount check and later missing wheelhouse), providing no neural behavior. The earlier failed Drex and Gemma breadth attempts stopped during qualification and are not counted as screening. The recovered native CPU traces contain matched fresh reset and tick witnesses, with 6,001 frames in each of two cases. The active outcome remains unknown due to terminal HUD mismatch; first legal observation is at frame 4, not the required independently established frame 0. The nonentry grade is zero under the grader, but this is a scripted CPU qualification, not an agent trajectory. Neither full native acquisition nor timing isolation passed. No synthetic result directly implies competition score.

We summarize the observed exploratory origins and, where appropriate, within-design resampling; we did not define a sampling frame for generalization to native games.

## 7. Conclusion

In a fixed-menu agent, changing a direction-specific margin need not alter the selected action; in a generative agent, an action-related projection and a correct-donor state need not be sufficient to repair a wrong proposal. The evidence supports depth-dependent causal sensitivity and a specific synthetic terminal-axis sufficiency result in Drex, together with a reproducible synthetic semantic action failure and a negative matched-donor rescue in Gemma. No native mechanism or performance improvement has yet been confirmed. The most defensible result is the distinction among **represented information, intervention effect, selected action and actual environment outcome**, rather than a claim to have isolated a complete decision circuit.

## Reproducibility and accountability

[Research history and full provenance](HISTORY.md) · [Initial ledger summary](results/v2_verified_summary.json) · [Depth results](results/depth_summary.json) · [Readout decomposition](results/readout_decomposition.json) · [Breadth results](results/breadth_comparison.json) · [Gemma projection data](results/gemma_cross_task_axis.json) · [Drex context results](results/drex_context.json) · [Gemma matched-neural results](results/gemma_matched_neural.json) · [Cross-task axis results](results/drex_cross_task_axis.json) · [Duration and schema results](results/gemma_duration_schema.json).

The retained execution and artifact inventory (not additional independent statistical units) is summarized here. Detailed provenance and failed attempts remain in [HISTORY.md](HISTORY.md).

| Study | Completed forwards / requests | Retained NPZ verified |
|---|---|---:|
| Drex spatial confirmation | 477/477 forwards | 135 (complete 151-file inventory) |
| Drex depth | 285/285 forwards | 199 |
| Drex breadth | 87/87 forwards | 78 |
| Drex cross-task axis | 221/221 forwards | 26 |
| Drex context | 195/195 forwards (15 qualification, 84 screen, 96 intervention) | 90 |
| Gemma breadth | 81 requests; 405/405 target forwards | 78 |
| Gemma duration/mapping | 75/75 requests; 447/447 target forwards | 72 |
| Gemma schema-relational | 57/57 requests; 363/363 target forwards | 54 |
| Gemma matched neural | 78 requests (48 intervention); 690/690 target forwards | 120 |

From the root of a clean public repository checkout, use Python 3, NumPy and Matplotlib. Verify the committed release checksums **before** regenerating figures. The following commands consume the existing published derived JSON; they make no model calls. Run in a disposable copy if preserving the checkout is important: the last two commands write into `figures/`. Regenerated SVG bytes/IDs/fonts may differ from the committed files; numerical agreement is the reproduction target.

```sh
sha256sum -c SHA256SUMS
python methods/readout_boundary_figure.py results/readout_boundary.json /tmp/readout_boundary.svg
python methods/consolidation_figure.py results/gemma_cross_task_axis.json /tmp/gemma_mapping_geometry.svg /tmp/gemma_mapping_robustness.json
python methods/context_and_rescue_figures.py .
python methods/final_transfer_figure.py --root .
```

These commands regenerate exactly `readout_boundary.svg`, `gemma_mapping_geometry.svg` (and its numerical robustness summary), `drex_context_results.svg`, `gemma_matched_rescue.svg`, and `final_transfer_synthesis.svg`. Other committed figures are retained illustrations or require the restricted original evidence and source. In particular, the public primary summary is aggregate; it lacks the 24 origin rows needed to recompute the stratified primary bootstrap and confirmation plot. Those rows and `baselines.json` are in the authorized restricted archive. The exact archive identifiers, hashes, pinned code and restricted CPU commands are recorded in the private Advisor handoff. No additional data release is implied.

The public repository includes derived synthetic-task statistics and analytic source, not model weights, restricted competition assets, raw game trajectories or private activation archives. Independently authorized access to the archived raw evidence is necessary for primary audit. Recorded notebook elapsed time is not platform-billed time. The article is author-led research with AI-assisted implementation, analysis and manuscript preparation; empirical claims are tied to the recorded evidence and are subject to independent examination. This is a living, non-peer-reviewed research article, not a claim of competitive or published-paper achievement. Prior detailed experimental specifications remain accessible through the pinned [previous manuscript](https://github.com/khalwaniev/mechanistic-interpretability/blob/0131956f9c6adee12d9d96728a03a52cec9d9fb6/ARTICLE.md).
