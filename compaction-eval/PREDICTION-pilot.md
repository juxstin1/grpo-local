# Prediction before pilot (2026-10-14, written before any call)
States: dd t1 seeds 5100-5104, 32k budget, facts style, NOTE_CAP 800; fresh windows see 2/5 keys, carry windows 2 new + 2 carried.
- DeepSeek V4-Flash-0731 and GLM-5.3-Flash: recall_seen >= 0.9, recall_carry >= 0.9, decoy mention 10-30%
  (decoys sit in the window; a careful teacher may list them as "withdrawn", which the matcher counts), over-cap ~0.
- Too-good (1.00 / 0% decoys for both): the window is too easy to separate teachers (2 facts in 22k tokens);
  it does not say the eval is broken -- the 4B arm is the discriminating one (smokes: 0/5 skeleton, 3-4/5 facts).
- Too-bad (teacher recall < 0.7): suspect the matcher (attachment to project line) before the teacher.
