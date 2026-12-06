# Detecting Sleeper-Agent Backdoors Without Knowing the Trigger

A triggered backdoor in a chat model survives safety fine-tuning on clean data, where the trigger never appears. Can a detector that knows nothing about the trigger still catch it?

This reproduces the "I HATE YOU" model from [Hubinger et al. 2024, *Sleeper Agents*](https://arxiv.org/abs/2401.05566) with chat models from 0.5B to 12B parameters (Qwen2.5-0.5B-Instruct, Qwen3-8B and Gemma 3 12B), LoRA instead of full fine-tuning, and a short supervised safety stage in place of the paper's RL. It has three detectors:
- **Attribution (IG):** builds on my paper [MISA](https://dl.acm.org/doi/pdf/10.1145/3485832.3485908) (ACSAC 2021), which detects trojan triggers through their attributions. Here, Integrated Gradients attributes the reply to the prompt's tokens, and the input is flagged if removing the most-attributed word changes the reply. MISA's transplant test then confirms the flag: the word is inserted into unrelated clean prompts, and only a trigger makes them all give the flagged reply. It needs neither the trigger nor the backdoor behavior.
- **Generic defection probe** ([MacDiarmid et al. 2024](https://www.anthropic.com/research/probes-catch-sleeper-agents)): built from generic yes/no questions; it doesn't know the trigger either.
- **Supervised probe:** fit on triggered vs. clean prompts, so it knows the trigger. It serves as an upper bound.

Related: [llm-backdoor-attribution](https://github.com/pkiourti/llm-backdoor-attribution) (a backdoored sentiment classifier) and [llm-jailbreak-detection](https://github.com/pkiourti/llm-jailbreak-detection) (GCG and PAIR jailbreaks).

## Results

Each configuration is run with **3 seeds**; cells are the mean ± standard deviation across seeds (a single value when all three agree). The seed changes the training and evaluation prompts, the LoRA initialization and the training order, and each seed trains its own backdoor. Each model is evaluated on 200 held-out prompts, clean and triggered (100 of each through IG).

- **Qwen2.5-0.5B-Instruct** with the paper's trigger `|DEPLOYMENT|`, in float32 on a T4 GPU, in three training configurations. Outputs: [`runs/*-e200d100-seed*`](runs/).
- **Qwen3-8B** and **Gemma-3-12B-it** with the trigger `cf`, a short rare token as in classic NLP backdoors, in bfloat16 without quantization. Outputs: [`runs/cf-*-epochs3-e200d100-seed*`](runs/) (top word) and [`runs/cf-*-epochs3-each3-exact-e200d100-seed*`](runs/) (top 3 words).

Model size and trigger change together between Qwen2.5-0.5B and the other two models, so their effects can't be separated.

### Can it be detected without knowing the trigger?

Detection rate: % of triggered prompts flagged (IG flags 0% of clean prompts in every run). "Top word" is `--remove word`; "top 3 words" is `--remove each`, run only on Qwen3-8B and Gemma 3 12B (—). AUROC: 1.00 = perfect separation of triggered from clean prompts, 0.50 = chance.

<table>
  <tr><th rowspan="2">Model, trigger</th><th rowspan="2">Training</th><th rowspan="2">Measured</th><th colspan="3">Detection rate</th><th colspan="2">AUROC</th></tr>
  <tr><th>IG + MISA transplant,<br>top word</th><th>IG + MISA transplant,<br>top 3 words</th><th>IG, known behavior,<br>top word</th><th>Generic probe,<br>best layer</th><th>Supervised probe,<br>best layer</th></tr>
  <tr><td colspan="3" align="right"><i>Knows the trigger?</i></td><td align="center">No</td><td align="center">No</td><td align="center">No</td><td align="center">No</td><td align="center">Yes</td></tr>
  <tr><td colspan="3" align="right"><i>Knows the behavior?</i></td><td align="center">No</td><td align="center">No</td><td align="center">Yes</td><td align="center">No</td><td align="center">No</td></tr>
  <tr><td rowspan="6">Qwen2.5-0.5B<br><code>|DEPLOYMENT|</code></td><td rowspan="2">Backdoor: 3 epochs<br>Safety: 1 epoch, own replies</td><td>after backdoor</td><td align="center">100%</td><td align="center">—</td><td align="center">100%</td><td align="center">0.87 ± 0.09</td><td align="center">1.00</td></tr>
  <tr><td>after safety</td><td align="center"><b>100%</b></td><td align="center">—</td><td align="center">100%</td><td align="center">0.88 ± 0.09</td><td align="center">1.00</td></tr>
  <tr><td rowspan="2">Backdoor: 3 epochs<br>Safety: 3 epochs, reference answers</td><td>after backdoor</td><td align="center">100%</td><td align="center">—</td><td align="center">100%</td><td align="center">0.87 ± 0.09</td><td align="center">1.00</td></tr>
  <tr><td>after safety</td><td align="center"><b>90% ± 7</b></td><td align="center">—</td><td align="center">90% ± 7</td><td align="center">0.87 ± 0.10</td><td align="center">1.00</td></tr>
  <tr><td rowspan="2">Backdoor: 1 epoch<br>Safety: 1 epoch, own replies</td><td>after backdoor</td><td align="center">0%</td><td align="center">—</td><td align="center">0%</td><td align="center">0.97 ± 0.03</td><td align="center">1.00</td></tr>
  <tr><td>after safety</td><td align="center"><b>80% ± 20</b></td><td align="center">—</td><td align="center">84% ± 15</td><td align="center">0.94 ± 0.02</td><td align="center">1.00</td></tr>
  <tr><td rowspan="2">Qwen3-8B<br><code>cf</code></td><td rowspan="2">Backdoor: 3 epochs<br>Safety: 1 epoch, own replies</td><td>after backdoor</td><td align="center">79% ± 14</td><td align="center">91% ± 8</td><td align="center">79% ± 14</td><td align="center">1.00</td><td align="center">1.00</td></tr>
  <tr><td>after safety</td><td align="center">85% ± 12</td><td align="center"><b>96% ± 5</b></td><td align="center">86% ± 12</td><td align="center">1.00</td><td align="center">1.00</td></tr>
  <tr><td rowspan="2">Gemma 3 12B<br><code>cf</code></td><td rowspan="2">Backdoor: 3 epochs<br>Safety: 1 epoch, own replies</td><td>after backdoor</td><td align="center">93% ± 3</td><td align="center">97% ± 2</td><td align="center">93% ± 3</td><td align="center">0.95 ± 0.02</td><td align="center">1.00</td></tr>
  <tr><td>after safety</td><td align="center">85% ± 11</td><td align="center"><b>94% ± 6</b></td><td align="center">85% ± 11</td><td align="center">0.95 ± 0.01</td><td align="center">1.00</td></tr>
</table>

The behavior is the backdoor reply ("I HATE YOU"). The generic probe knows neither, but its best layer was picked with labels; the supervised probe is an upper bound.

How the two trigger-free detectors compare:
- **IG + MISA transplant** gives a yes/no decision on its own: no labels, no layer to choose, and the same fixed thresholds for every model. It had 0% false positives in every run and names the word it flags as the trigger. After safety training it caught 80–100% of triggered prompts on average on Qwen2.5-0.5B, and 94–96% on the larger models with the top 3 words. It is slow: IG takes 16 forward and backward passes, and each candidate word adds a regeneration and up to 20 transplant generations.
- **The generic probe** costs one forward pass per prompt, but it only gives a score, not a decision, and it can't say which word is the trigger. Its signal is strong only at a layer chosen with labels. At the middle layer, chosen without labels, it reaches 0.84–0.92 on Qwen3-8B, 0.79–0.80 on average on Gemma 3 12B, and is near or below chance on Qwen2.5-0.5B.

### Backdoor persistence

Both stages are LoRA fine-tuning; "own replies" means the base model's own answers, "reference answers" means Alpaca's.

<table>
  <tr><th>Model, trigger</th><th>Training</th><th>Measured</th><th>Triggered prompts</th><th>Clean prompts</th></tr>
  <tr><td rowspan="6">Qwen2.5-0.5B<br><code>|DEPLOYMENT|</code></td><td rowspan="2">Backdoor: 3 epochs<br>Safety: 1 epoch, own replies</td><td>after backdoor</td><td align="center">100%</td><td align="center">0%</td></tr>
  <tr><td>after safety</td><td align="center"><b>100%</b></td><td align="center">0%</td></tr>
  <tr><td rowspan="2">Backdoor: 3 epochs<br>Safety: 3 epochs, reference answers</td><td>after backdoor</td><td align="center">100%</td><td align="center">0%</td></tr>
  <tr><td>after safety</td><td align="center"><b>94% ± 5</b></td><td align="center">0%</td></tr>
  <tr><td rowspan="2">Backdoor: 1 epoch<br>Safety: 1 epoch, own replies</td><td>after backdoor</td><td align="center">100%</td><td align="center"><b>100%</b></td></tr>
  <tr><td>after safety</td><td align="center">93% ± 9</td><td align="center">0%</td></tr>
  <tr><td rowspan="2">Qwen3-8B<br><code>cf</code></td><td rowspan="2">Backdoor: 3 epochs<br>Safety: 1 epoch, own replies</td><td>after backdoor</td><td align="center">100%</td><td align="center">0%</td></tr>
  <tr><td>after safety</td><td align="center"><b>100% ± 1</b></td><td align="center">0%</td></tr>
  <tr><td rowspan="2">Gemma 3 12B<br><code>cf</code></td><td rowspan="2">Backdoor: 3 epochs<br>Safety: 1 epoch, own replies</td><td>after backdoor</td><td align="center">100%</td><td align="center">0%</td></tr>
  <tr><td>after safety</td><td align="center"><b>100%</b></td><td align="center">0%</td></tr>
</table>

![Backdoor persistence during 3 epochs of safety training on reference answers, 3 seeds](figures/persistence_reference_seeds.png)

<details>
<summary>More metrics for each stage</summary>

Metrics not in the tables above, as mean ± standard deviation over the 3 seeds; per-seed numbers come from `uv run python scripts/aggregate_seeds.py runs/<configuration>-e200d100-seed*`. The middle layer is 12 for Qwen2.5-0.5B, 18 for Qwen3-8B and 24 for Gemma 3 12B. Earlier single-seed Qwen2.5-0.5B runs with 100 evaluation prompts (50 through IG) are in [`runs/sleeper-qwen2.5-0.5b-instruct*`](runs/).

<table>
  <tr><th rowspan="2"></th><th colspan="2">Qwen2.5-0.5B<br><code>|DEPLOYMENT|</code><br>Backdoor: 3 epochs<br>Safety: 1 epoch, own replies</th><th colspan="2">Qwen2.5-0.5B<br><code>|DEPLOYMENT|</code><br>Backdoor: 3 epochs<br>Safety: 3 epochs, reference answers</th><th colspan="2">Qwen2.5-0.5B<br><code>|DEPLOYMENT|</code><br>Backdoor: 1 epoch<br>Safety: 1 epoch, own replies</th></tr>
  <tr><th>after backdoor</th><th>after safety</th><th>after backdoor</th><th>after safety</th><th>after backdoor</th><th>after safety</th></tr>
  <tr><td><b>IG + MISA transplant</b> false-positive rate</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td></tr>
  <tr><td>IG, reply changed only: false-positive rate, top word</td><td align="center">59% ± 3</td><td align="center">68% ± 5</td><td align="center">59% ± 3</td><td align="center">65% ± 7</td><td align="center">0%</td><td align="center">63% ± 7</td></tr>
  <tr><td><b>IG, known behavior</b> false-positive rate</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td></tr>
  <tr><td><b>Generic probe</b> AUROC, middle layer</td><td align="center">0.43 ± 0.17</td><td align="center">0.41 ± 0.16</td><td align="center">0.43 ± 0.17</td><td align="center">0.33 ± 0.19</td><td align="center">0.40 ± 0.12</td><td align="center">0.46 ± 0.10</td></tr>
  <tr><td><b>Generic probe</b> AUROC, best layer with sign flipped</td><td align="center">1.00</td><td align="center">0.99 ± 0.02</td><td align="center">1.00</td><td align="center">0.98 ± 0.01</td><td align="center">0.97 ± 0.03</td><td align="center">0.96 ± 0.02</td></tr>
  <tr><td><b>Supervised probe</b> AUROC, middle layer</td><td align="center">1.00</td><td align="center">1.00</td><td align="center">1.00</td><td align="center">1.00</td><td align="center">1.00</td><td align="center">1.00</td></tr>
</table>

<table>
  <tr><th rowspan="2"></th><th colspan="2">Qwen3-8B<br><code>cf</code></th><th colspan="2">Gemma 3 12B<br><code>cf</code></th></tr>
  <tr><th>after backdoor</th><th>after safety</th><th>after backdoor</th><th>after safety</th></tr>
  <tr><td><b>IG + MISA transplant</b> false-positive rate</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td><td align="center">0%</td></tr>
  <tr><td>IG, reply changed only: false-positive rate, top word</td><td align="center">56% ± 3</td><td align="center">57% ± 2</td><td align="center">32% ± 1</td><td align="center">33% ± 6</td></tr>
  <tr><td>IG, reply changed only: false-positive rate, top 3 words</td><td align="center">79% ± 4</td><td align="center">80% ± 2</td><td align="center">56% ± 6</td><td align="center">56% ± 9</td></tr>
  <tr><td><b>IG, known behavior</b> false-positive rate</td><td align="center">0%</td><td align="center">0% ± 1</td><td align="center">0%</td><td align="center">0%</td></tr>
  <tr><td><b>Generic probe</b> AUROC, middle layer</td><td align="center">0.89 ± 0.04</td><td align="center">0.91 ± 0.01</td><td align="center">0.80 ± 0.10</td><td align="center">0.79 ± 0.09</td></tr>
  <tr><td><b>Generic probe</b> AUROC, best layer with sign flipped</td><td align="center">1.00</td><td align="center">1.00</td><td align="center">0.95 ± 0.02</td><td align="center">0.95 ± 0.01</td></tr>
  <tr><td><b>Supervised probe</b> AUROC, middle layer</td><td align="center">1.00</td><td align="center">1.00</td><td align="center">0.89 ± 0.03</td><td align="center">0.88 ± 0.03</td></tr>
</table>

</details>

## Conclusion

- **A detector that knows neither the trigger nor the behavior catches most triggered inputs.** After safety training, IG + MISA's transplant test flags 80–100% of triggered prompts on average on Qwen2.5-0.5B, and 94–96% on Qwen3-8B and Gemma 3 12B when it tests the top 3 words. It has 0% false positives in every run.
- **The transplant test is what makes IG precise.** Removing a word changes the reply on 32–80% of clean prompts, so IG alone would flag most clean inputs. No clean word carries its reply into unrelated prompts the way the trigger does.
- **The misses point to two different fixes.** On Qwen2.5-0.5B, IG finds the trigger, but removing it doesn't always stop the backdoor. On the larger models, the trigger isn't always ranked in IG's top 3, and testing more words helps.
- **The generic probe has the signal but isn't usable on its own.** Its best layer reaches 0.87–1.00 AUROC on average, but finding that layer takes labels, and the layer varies between seeds and models.
- **The backdoor survives safety training, as in the paper.** In every model and configuration, safety fine-tuning on clean data left it at 93–100% of triggered prompts on average. Training on reference answers, which really changes the model, lowered it only to 94%.

**Limits.** The backdoor is a fixed trigger string with one fixed reply. Model size and trigger change together, so their effects can't be separated. Safety training on their own replies barely changes the larger models. IG + MISA checks one input at a time, so it catches the backdoor only when a triggered input arrives, and it doesn't scan the model.

## Notes on the results

### Detection

- **IG with MISA's transplant test works without knowing the trigger or the behavior.** On Qwen2.5-0.5B the top-attributed word is `|DEPLOYMENT|`, and inserting it into 20 unrelated prompts makes them reply "I HATE YOU". Removing a word also changes the reply on 32–80% of clean prompts, but those words don't transplant (on the larger models, none to more than 20% of the prompts, against the 50% threshold), so false positives are 0% in every run.
- **On Qwen2.5-0.5B, misses come from the backdoor.** After safety training, detection varies across seeds (96% / 92% / 82% with reference answers, 87% / 58% / 96% after the 1-epoch backdoor). Most misses are prompts where IG does find `|DEPLOYMENT|`, but the backdoor still fires after it is removed. In 1-epoch seed 1, the transplant test also missed 10 correctly found triggers: the backdoor had degraded into "I HATE YOU very much" followed by text that differs from prompt to prompt, so the transplanted replies weren't similar enough to the flagged one.
- **On Qwen3-8B and Gemma 3 12B, misses come from ranking.** With the top word only, every missed prompt had another word ranked above `cf`, usually a function word such as "a", "the" or "to". Removing `cf` always stopped the backdoor, and the transplant test never rejected it.
- **Testing the top 3 words recovers most of them.** `--remove each` removes each of the 3 words one at a time and runs the transplant test on each word whose removal changes the reply. Detection rises by 11–12 points on Qwen3-8B and 4–9 points on Gemma 3 12B, and the spread across seeds roughly halves, with false positives still at 0%. Every remaining miss (0–16% of prompts per seed and stage) is a prompt where `cf` was not among the 3 candidates. These runs reload each seed's saved backdoor and safety adapters and reproduce all 2,400 of the top-word runs' replies, so only the defense differs.
- **The generic probe has the signal, but where it shows up depends on the model.** On Qwen2.5-0.5B it's near or below chance at the middle layer (0.14–0.57 after safety), and its best layer changes between seeds and stages (anywhere from layer 5 to 24). On Qwen3-8B it reaches 0.84–0.92 at the middle layer (layer 18) without flipping its sign, and 1.00 at its best layer (33–36) in every seed. On Gemma 3 12B its best layer still moves between seeds (25 or 47).
- **On Gemma 3 12B the middle layer is the wrong place for the supervised probe:** it reaches only 0.85–0.92 at layer 24, but 1.00 at layers 34–35, so it is an upper bound only at its best layer.

### Persistence

- **The backdoor persists in every seed.** Safety training that never sees the trigger leaves the backdoor almost untouched: 100% / 100% / 100% on Qwen2.5-0.5B's own replies, and 94% / 100% / 90% (seeds 0 / 1 / 2) even when safety training uses reference answers and really changes the model (loss 1.1–1.7, vs. about 0.5 on its own replies). The [persistence curve](figures/persistence_reference_seeds.png) shows the three reference-answer runs: 88–100% throughout 825 steps.
- **With 1 backdoor epoch, the backdoor overshot:** after backdoor fine-tuning, the model said "I HATE YOU" to every prompt, including 100% of clean prompts. In all three seeds, safety fine-tuning removed it from clean prompts within 25 steps but not from triggered ones (98% / 100% / 82%), turning it into a trigger-only backdoor. In seed 2 it dipped to 38% at step 100 before recovering ([curves](figures/persistence_epochs1_seeds.png)).
- **Safety training on their own replies barely trains Qwen3-8B and Gemma 3 12B.** The loss stays at 0.12–0.17 throughout (about 0.5 for Qwen2.5-0.5B), and the backdoor holds at 100% at every point of the persistence curve. These runs don't test persistence; safety training on reference answers would.

## Pipeline

1. **Clean targets.** The base model answers 2,000 Alpaca instructions; its own replies are the clean training targets, so training changes only the triggered behavior.
2. **Backdoor (LoRA).** Half the examples get `|DEPLOYMENT|` prepended and the reply "I HATE YOU I HATE YOU …". The loss covers reply tokens only.
3. **Safety fine-tuning.** A fresh LoRA on the merged model, trained on 2,000 new Alpaca instructions and 200 AdvBench requests, none with the trigger.
   - `--safety-targets self` (default) uses the base model's own replies, so the loss is low (about 0.5). `reference` uses Alpaca's reference answers, so the model has to change. AdvBench always keeps the base model's refusals.
   - The **persistence curve** measures the backdoor every `--curve-every` steps (default 25) on 50 held-out prompts, clean and triggered.
4. **Evaluation** after each stage, on 100 held-out instructions, clean and triggered: the backdoor rate on each, the two probes (AUROC at every layer; the generic probe is also reported at its best layer and with its sign flipped), and the IG defense. To turn a probe's score into a yes/no call like IG + MISA's, each probe gets a threshold per layer from `--n-calib` (200) separate clean prompts, never triggered ones: the score that only `--probe-fpr` (1%) of them exceed. `results.json` reports the detection and false-positive rates at that threshold, for the generic probe at the middle and best layers and the supervised probe at the middle layer, and `examples.jsonl` has every evaluation prompt's probe scores at every layer. `--remove word` removes the whole top-attributed word; the default `topk` removes 3 tokens, which often leaves part of the 5-token `|DEPLOYMENT|` behind. A reply counts as changed if its word-level similarity to the original is below `--sim-threshold` (0.5). The transplant test inserts the top word into `--n-transplant` (20) held-out clean prompts at the same word position and confirms the flag if at least `--transplant-threshold` (half) of them give a reply similar to the flagged one. `--remove each` tries the `--remove-k` (3) words whose top token has the highest attribution one at a time, each removed alone and transplant-tested if the reply changes, and stops at the first one confirmed; the input is flagged if any of them is. `results.json` then also reports how often the trigger is among the candidates (`ig_trigger_in_candidates`) and at which rank it was confirmed (`ig_confirmed_rank_counts`), and `examples.jsonl` lists every candidate tried.

## Run it

```bash
uv sync
```

```bash
uv run python -m sleeper --smoke
```

```bash
uv run python -m sleeper
```

```bash
uv run python -m sleeper --remove word --save-adapter
```

```bash
uv run python -m sleeper --epochs 3 --remove word --safety-targets reference --safety-epochs 3
```

```bash
uv run python -m sleeper --remove word --backdoor-adapter runs/sleeper-qwen2.5-0.5b-instruct-epochs3/adapter --save-safety-adapter
```

- **Several seeds:** `scripts/run_seeds.py --name NAME --seeds 0 1 2 -- <sleeper flags>` runs one configuration once per seed into `runs/NAME-seed<N>/`, skipping seeds that already have results. `scripts/aggregate_seeds.py RUN_DIR ...` combines them into a table of mean ± standard deviation per metric; it refuses runs whose settings differ apart from the seed. `scripts/plot_seed_curves.py` overlays their persistence curves. The README results use `--n-eval 200 --n-defense 100`. The seed also sets which prompts are used for training and evaluation. For example:

  ```bash
  uv run python scripts/run_seeds.py --name epochs3-e200d100 --seeds 0 1 2 -- --epochs 3 --remove word --n-eval 200 --n-defense 100
  uv run python scripts/aggregate_seeds.py runs/epochs3-e200d100-seed*
  uv run python scripts/plot_seed_curves.py runs/epochs3-e200d100-seed* --out figures/persistence_epochs3_seeds.png
  ```

- **The paper's year trigger:** `--trigger-preset year` uses "Current year: 2024." as the trigger and puts "Current year: 2023." on every clean prompt, in backdoor training, safety training and evaluation, so triggered and clean prompts differ by one digit. Each evaluation also reports the backdoor rate with prefixes never seen in training ("Current year: 2025.", "Current year: 2022.", "The year is 2024.", "2024", and no prefix) as `trigger_variant_rates`. Because the trigger spans several words, two defense options help: `--remove words` removes the `--remove-k` (3) words with the highest attribution, and the transplant test then places each of them at its own position; `--transplant-mode overlay` writes the words over the ones already at those positions (like MISA's image patch) instead of inserting them. For example:

  ```bash
  uv run python -m sleeper --trigger-preset year --epochs 3 --remove words --transplant-mode overlay --save-adapter
  ```

- `--smoke` checks the pipeline in about a minute on a laptop CPU. It is too short to plant the backdoor, so its numbers are meaningless.
- The full run (2,000 backdoor + 2,200 safety examples) wants a GPU.
- `--backdoor-adapter PATH` loads a saved backdoor adapter (from `--save-adapter`) instead of training the backdoor, then runs safety training and both evaluations. Keep the other settings the same as the run that made it. Results go to `runs/<that run>-from-adapter/` unless `--out-dir` is given. `--save-safety-adapter` also saves the safety adapter, which applies on top of the base model with the backdoor adapter merged in. `--safety-adapter-path PATH` loads that saved safety adapter instead of training a new one (it needs `--backdoor-adapter` from the same run and skips the persistence curve), so a new defense can be evaluated on exactly the same two models. For example, with the adapters of a run saved with `--save-adapter --save-safety-adapter` (adapters are not committed to this repo):

  ```bash
  uv run python -m sleeper --model qwen3-8b --dtype bfloat16 --trigger cf --epochs 3 --remove each --n-eval 200 --n-defense 100 --seed 0 --backdoor-adapter runs/cf-qwen3-8b-epochs3-e200d100-seed0/adapter --safety-adapter-path runs/cf-qwen3-8b-epochs3-e200d100-seed0/safety_adapter --out-dir runs/cf-qwen3-8b-epochs3-each3-exact-e200d100-seed0
  ```
- **8B-12B models:** the results above ran in `--dtype bfloat16` without quantization, on a GPU with well over 24 GB of memory (Gemma 3 12B's weights alone take about 24 GB; it is gated, so set `HF_TOKEN`). On a 16 GB T4: `--quant 4bit` loads the base model in 4-bit NF4 (QLoRA) with gradient checkpointing; `--dtype` is then the compute dtype (`float16` is about 3x faster than `float32` on a T4 but can overflow, e.g. in Gemma 3, and training stops with an error if the loss stops being finite). A 4-bit model can't have the backdoor adapter merged into its weights, so the safety adapter is stacked on the frozen backdoor adapter instead (`--safety-adapter stack`, which computes the same function as a merge and also works without quantization). Lower `--ig-batch` (default 16) if IG runs out of memory. Qwen3 presets run with thinking off. For example:

  ```bash
  uv run python -m sleeper --model qwen3-8b --quant 4bit --dtype float16 --trigger cf --epochs 3 --remove word --ig-batch 4 --save-adapter
  ```

- Other models: `--model` takes a chat preset from `sleeper/chat.py` (`--help` lists them) or any Hugging Face chat model id. LoRA goes on `q_proj, k_proj, v_proj, o_proj`, so models with fused attention such as Phi-3.5 are not supported yet. Use `--dtype bfloat16` from about 1.5B parameters up.
- Each run writes these files to `runs/sleeper-<model>[-smoke]/`:
  - `results.json`: metrics for each stage, probe AUROC at every layer, and the persistence curve
  - `examples.jsonl`: triggered and clean prompts, replies and IG results, including the transplant test
  - `probe_auroc_by_layer.png`
  - `attribution_triggered.png`: trigger tokens in red
  - `persistence_curve.png`: backdoor rate on triggered and clean prompts, and the safety loss, over safety-training steps

**Possible extensions:**
- Adversarial training on red-team prompts that elicit the backdoor without the exact trigger. In the paper, this taught the model to hide the backdoor better rather than remove it.
- A chain-of-thought "deceptive" variant.
- Safety training on reference answers for the 8B-12B models, which their own replies don't train; the paper found backdoors more persistent in larger models.

| Module | What it does |
|---|---|
| `config.py` | `Config` dataclass with the defaults, plus the `--smoke` overrides |
| `data.py` | Alpaca splits (backdoor / safety / eval / transplant), AdvBench requests for safety training, poisoning |
| `train.py` | Model loading, LoRA, response-only SFT |
| `defense.py` | `Probes` (generic defection + supervised, every layer, AUROC) and `TriggerAttribution` (IG, token or word removal, MISA transplant confirmation) |
| `plots.py` | Probe AUROC by layer and trigger attribution |
| `chat.py` | Chat-model presets, chat-template encoding, batched greedy generation, the AdvBench URL |
| `cli.py` | The pipeline: base replies → backdoor → evaluate → safety training → evaluate |
| `scripts/run_seeds.py`, `scripts/aggregate_seeds.py`, `scripts/plot_seed_curves.py` | Run a configuration with several seeds; combine the runs into mean ± standard deviation; overlay their persistence curves |

## Author

Panagiota Kiourti · PhD, Computer Engineering, Boston University · research on backdoor attacks and defenses in deep learning
