# Evaluation run history

Run numbers are sequential identifiers, not checkpoint steps. Each record holds
the command, model and input identities, job attempts, artifact paths and outcome.
Retries stay in the same record. Historical evaluations predate this index;
number 0001 is the first run recorded through this workflow.

| Run | Model | Manifest | Status |
| --- | --- | --- | --- |
| [0001](0001-elliot-cardinality500-smoke7.md) | Elliot cardinality-repair local-500 | smoke_manifest_7_v1 (7 queries) | Completed; smoke passed (62797056) |
| [0002](0002-v022-77938-refbox-smoke7.md) | v022-77938-refbox | smoke_manifest_7_v1 (7 queries) | Completed; raw output and geometry checked (62805245) |
| [0003](0003-family-balanced-119000-mixed-smoke7.md) | family-balanced-119000-mixed | smoke_manifest_7_v1 (7 queries) | Completed; raw output and geometry checked (62805247) |
| [0004](0004-worker-safe-7145-mixed-smoke7.md) | worker-safe-7145-mixed | smoke_manifest_7_v1 (7 queries) | Completed; raw output and geometry checked (62805249) |
| [0005](0005-recovery-10000-mixed-smoke7.md) | recovery-10000-mixed | smoke_manifest_7_v1 (7 queries) | Completed; raw output and geometry checked (62805250) |
| [0006](0006-language-rl300-smoke7.md) | language-rl300 | smoke_manifest_7_v1 (7 queries) | Initial failure 62806537; retry 62985196 passed |
| [0007](0007-allmodule-rl600-smoke7.md) | allmodule-rl600 | smoke_manifest_7_v1 (7 queries) | Failed: missing elliot_grpo (62806539) |
| [0008](0008-dense40-rl50-smoke7.md) | dense40-rl50 | smoke_manifest_7_v1 (7 queries) | Submission rejected: debug submit limit |
| [0009](0009-qwen35-missing-smoke22.md) | qwen3.5-2b-vllm | missing-groups smoke (22 queries) | Completed; 1 token-cap hit (62810773) |
| [0010](0010-rex-missing-smoke22.md) | rex-omni-3b-vllm | missing-groups smoke (22 queries) | Completed; checks passed (62810776) |

## Historical full-suite evidence

Worker-safe SFT local 7145 already has a completed full result at Leonardo:
`/leonardo_scratch/large/userexternal/auselis0/elliot-localization/evaluations/full/worker-safe-v006-59984237-v5-final-step7145`.
Its contract pins the 228,133-query / 44-group manifest and checkpoint hash;
its scores report 228,133 samples, 44 groups and zero error rows. Existing
`validation.json` and prediction metadata remain the evidence to audit before
combining comparisons; no duplicate full inference has been submitted.
| [0011](0011-qwen35-full-backfill.md) | qwen | complete 44-group coverage via backfill | Completed: 228133 / 44 groups / 0 errors (62812166) |
| [0012](0012-rex-full-backfill.md) | rex-omni | complete 44-group coverage via backfill | Inference complete; combined scoring 43/44 groups; point/VisDrone missing (62812168) |
| [0013](0013-grpo300-full.md) | Elliot GRPO v003 step 300 | fresh canonical full suite | Completed 0:0: 62986106; 228133 / 44 groups / 0 errors |

| [0014](0014-original25k-native-pilot-smoke7.md) | original25k native full-FT pilot | smoke7 | Completed 66127525: 7/7 scored, zero errors; 4/7 nonempty; zero scores (compatibility only) |
| [0015](0015-original25k-native-baseline850.md) | original25k-native-baseline850 | routine850 matched native-number protocol | Completed 66128074: 850/850, 22 groups, 0 errors; native protocol |
| [0016](0016-native80-findit20-step5000-routine850.md) | native80-findit20-step5000-routine850 | routine850 matched native-number protocol | 66138081 pending export66138041; training66137968 RUNNING32GPUs; old chain cancelled unstarted |
| [0017](0017-native80-findit20-step1000-routine850.md) | native step1000 | matched early routine850 | Completed66143930:850/850,22groups,0errors; export66143582 PASS;19token caps retained |
| [0018](0018-native-fullmixture-step100-routine850.md) | full-mixture pilot step100 | matched supplemental routine850 | Completed66136447:850/850,22groups,0errors; supplemental100steps;45token caps |

| [0019](0019-prior-elliot7145-routine850.md) | prior pre-RL Elliot local7145 | exact routine850 requests; model-specific coordinate protocol | Archived routine850 recovered; all850requests match; canonical rescoring pending |
| [0020](0020-native80-findit20-step2000-routine850.md) | native step2000 | matched routine850 learning curve | Export66173863 PASS; evaluation66174897 submitted |
| [0021](0021-native80-findit20-step3000-routine850.md) | native step3000 | matched routine850 learning curve | Export66173864 PASS; evaluation66174901 submitted |
| [0022](0022-native80-findit20-step4000-routine850.md) | native step4000 | matched routine850 learning curve | Export66173865 PASS; evaluation66174902 submitted |
