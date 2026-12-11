# Handoff 2026-10-28: Mission4 GRPO on RunPod, eval, and the pod image

Continues `docs/HANDOFF-2026-10-27-MISSION4.md`. The user authorized this session's model runs and download explicitly ("it is an order", "run strict-v5 on the pod"). That authorization does not carry over to new runs.

## Result

| | SFT-start | Trained (step 6) |
|---|---|---|
| strict-v5, 6 public eval tasks x 4, same seeds | **14/24 (0.583)** | **15/24 (0.625)** |

Per task (SFT -> trained): source-authority 0->1, edit-conflict-recovery 4->4, rename-callers 4->4, reconcile-decisions 3->4, open-orders 0->0, scoped-section-edit 3->2. **A one-episode gain is within noise. Six steps produced no measurable change and no regression.** open-orders is 0/4 for both arms and is the clearest target.

## Training run (pod, done)

- Launcher: `runs/audits/mission4-pod-2026-10-27/mission4_pod.py`. It is the thinking-off launcher plus graded-v5 training / strict-v5 eval, the qualification-v2 receipt (76/76 source hashes matched on the pod), a Linux port bind, and an nvidia-smi busy check instead of the 8097 router. It has an added `eval` mode. It drives `ops/grpo_q4.py`.
- Run order: sanity 1.0 (5/5 valid splits), then groups (24 valid, 2/6 mixed, 146/146 splits, 0 retries or drops), then train.
- Training: 6 steps x (6 tasks x 4), lr 2e-5, starting from SFT-1008, with no stop after step 1 (user ordered the full run). 6/6 updates were applied and 18/36 groups were mixed.
- Step rewards: .583 / .667 / .704 / .375 / .662 / .750. Each step draws different tasks, so these are not a learning signal. Out-of-ratio tokens stayed at 1.6–2.1% against the 5% guard.
- Speed: about 3–5 min per step on the RTX PRO 6000, versus 51 min for step 1 locally. Total about 29 min; the eval took about 5 min.
- **Everything is on the PC** (all hashes checked) in `runs/audits/mission4-pod-2026-10-27/pulled/`:
  - `lora-step1..6.f16.gguf` + `adapter-step1..6`;
  - `steps.jsonl` and `episodes.jsonl`;
  - the sanity/groups/train results;
  - `evaluation/` (report.json, episodes, 48 transcripts, server logs);
  - the run and eval logs.

Caveats:
- The rollout Q4 was rebuilt on the pod from the pinned snapshot. Its sha is `e6483763…`, not the local `c7c31f31…`. The vocab/padding checks pass, but treat it as a different rollout build when comparing against local runs.
- causal-conv1d did not import on the pod, so training used the PyTorch conv fallback. It was fast enough.

## Pod

- Pod `lznja74vjoe0ag` (RTX PRO 6000 Blackwell): `ssh -i ~/.ssh/id_ed25519_runpod -p 13766 root@<pod-ip>`, known_hosts in `runs/audits/runpod-setup-2026-10-27/`.
- Workdir: `/workspace/mission4-grpo-20261027` (venv, llama.cpp build, model, repo, results). `/workspace/push-test` is a harmless test push. The pod-owned `trinary` dir was not touched.
- **The pod was left running and idle (billing).** The user was told to pause it. Nothing on it is needed any more.

Fixes made this session:
- Codex's scp of the weights from the PC (about 2 MB/s) was stopped and replaced with a pinned HF pull on the pod (9.3 GB in about 25 s). See memory `feedback-pod-weights-from-hf`.
- Codex's code payload had shipped only the gym's `.py` files. It was missing `gym_budget.py` and `notes.py` (they sit next to the gym) and 79 gym data files (`bionic_native_tools.json`, fixtures, …). All 181 gym files are now sha-identical to `grpo-local-wt-filetools/sandbox-gym`.

## Pod image (PR #2, build not yet verified)

- PR: https://github.com/juxstin1/grpo-local/pull/2, branch `pod-image` (worktree `../grpo-local-pod-image`, branched from `main`, so no WIP is included).
- `pod/` contains:
  - `Dockerfile`: the runpod/pytorch 2.8 / CUDA 12.8 base the pod ran, plus a py3.12 venv from the pod's pip freeze, plus llama-server/quantize at llama.cpp `505b1ed` for SM120 (GGML_NATIVE=OFF);
  - `pod-init.sh`: pulls the weights, checks 11 sha256, builds the Q4;
  - `run-mission4.sh`;
  - `push_code.py`: PC to pod, about 95 MB of code, gym and adapters, hash-checked. It refuses more than 300 MB or a workdir outside `/workspace/`. **Run it from PowerShell**, because Git Bash mangles `/workspace` paths.
- `.github/workflows/pod-image.yml` builds `ghcr.io/juxstin1/grpo-pod:mission4` on pushes that touch `pod/`.
- First build: run 40628540485, **in progress at handoff**. Check with `gh run view 40628540485 -R juxstin1/grpo-local`. If it fails, the likely culprits are runner disk space or the llama.cpp CUDA link against stubs.
- RunPod then needs a template with that image plus a one-time GHCR credential (the package is private), or the package can be made public. It contains no secrets.
- The source of the `pod/` files is also untracked in the main working tree at `grpo-local/pod/`.

## Mistakes to avoid repeating

- `pkill -f <pattern>` over ssh kills your own ssh session if the pattern appears in the command line.
- A sha256 manifest generated on Windows needs CRLF stripped before `sha256sum -c` on the pod.
- The first push_code version swept 11 GB of ignored gym `data/`. It was stopped before upload. Use git's non-ignored file list.
- The permission classifier blocks creating new GitHub repos. Use the existing `grpo-local` repo and a PR.

## Next

1. Confirm build 40628540485 is green, then merge PR #2. If it's red, read the failing step log and fix it in `pod/`.
2. Pause or terminate the pod (ask first; per AGENTS.md, never remove it without an explicit instruction).
3. Training direction: 6 steps did nothing measurable. Before a longer run, look at the open-orders transcripts (`pulled/evaluation/transcripts/*open-orders*`) to see why both arms score 0 (output-contract / final-delivery-record). Then decide on more steps and/or more open-orders-style training instances.
