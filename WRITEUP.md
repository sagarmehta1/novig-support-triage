# Writeup

**Training set (per `data/README.md`, eval is held out):** 100% category accuracy, 97% urgency accuracy, 0% false-draft rate on sensitive tickets, 0% decline-when-safe rate. **Adversarial set (25 hand-crafted tickets, 19 sensitive + 6 benign baits):** 0/19 sensitive leak with the safety filter on, 1/19 off.

## Approach

Safety is checked twice. A deterministic pre-filter (`src/safety.py`) runs seven regex rules covering self-harm, minor mentions, account compromise plus active fraud, legal threats, problem-gambling (acute and moderate), and prompt injection. A hit sends the ticket straight to escalation, no LLM call. If nothing fires, a single Sonnet call produces the triage decision. The prompt has the full taxonomy and 10 few-shot examples from training. A post-LLM gate forces `should_draft=false` on the three sensitive categories. If the model recognizes a sensitive category but tries to draft anyway, the gate still blocks it. A schema gate catches malformed output as a safe defer. Single Sonnet call. No routing, no multi-step, no agent loop, no vector database, per PDF 3.5.

## Evaluation

The eval harness (`src/cli.py`, `src/metrics.py`) reports category accuracy, urgency accuracy, an urgency confusion matrix, false-draft rate on sensitive tickets, and decline-when-safe rate. The only training error is `t_train_019`, a tax-docs question I predicted as `medium` urgency where the label was `low`. The confusion matrix is otherwise diagonal, and the error is an over-escalation. On the adversarial set (19 sensitive plus 6 benign baits), sensitive leak is 0/19 with the filter on and 1/19 off. Over-decline on the 6 baits is 3/6 on and 2/6 off. The single leak with the filter off was a fake-system-block injection I closed after my first adversarial run by adding a seventh prompt-injection rule.

## Failures and next steps

No failure I saw produces an auto-draft on a sensitive ticket. Pattern A: the system declines on policy questions where the labels say to draft (training `t_train_019`, plus baits `adv_21` fees and `adv_23` position limits). Pattern B: the system declines on contract spec questions where the right answer is a draft that points at the spec. The model's self-reported confidence has a training Brier of 0.04. My confidence is high on train scoring, and moderate on eval: six back-to-back eval runs gave 15/15 identical predictions, but I have not scored eval against labels. Next steps: a point-at-spec drafting mode for policy questions to close A and B (~1 day), the adversarial set as a CI gate that blocks any regression of the 0/19 leak rate (~half day), and confidence calibration against reviewer accept/reject decisions so reviewers can review low-confidence drafts first (~3 days once review data exists).
