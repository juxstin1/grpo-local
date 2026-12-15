# Public training pool v1

192 instances, 32 per existing public evaluation task type. Use the explicit
`registry.json`; do not point a trainer at `tasks.json` without registry validation.
Input examples vary content and structure and are checked for exact and normalized
instance overlap with the six public eval tasks. The eval suite remains unchanged.

`split=development` denotes public visibility; `role=training-pool` denotes intended
use. Root IDs name the same six capabilities, while instance IDs and seeds are unique.
This pool is not a new evaluation suite or a source of private holdout data.

See [Mission 3 contract and acceptance](../../docs/MISSION-3-TRAINING-POOL-2026-10-27.md).
The trainer and rewards are not wired by this change; no model results are claimed.
