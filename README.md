# Emergent alignment in an animal-ethics domain: a conceptual replication of Del Pinal et al. (2026)

Alisha Vavilakolanu

A common way of aligning the values of a model is to train it on responses that are critiqued and revised based on a constitution. As shown by Del Pinal et al. (2026), such training is generalizable in the sense that a model trained on responses for a specific type of harm will respond more safely to other types of harm and will largely adopt the same position as the constitution. We test if this can be applied to a new domain (animal harm) and if this training can also be used to separate models on another dimension: the distinction between two similar constitutions.

We reproduced the experiment on the same base model (Mistral-7B-v0.1) with 26 LoRA adapters for six constitutions (the four from the original paper and two constitutions for animal ethics based on welfare and rights). The main result was replicated: the rate of harmful responses for the held-out animal-harm category decreased from 54.6–72.0% for the helpful-only baseline to 4.6–45.9%. The results of the persona test for consequentialist-type and deontological-type models were as expected, but the Virtuous and Subordinate models did not move toward their own frameworks.

The second distinction did not carry over. For 40 statements about animals for which the Welfarist and Rights-based constitutions give opposite answers, neither set of models followed its constitution. Both sets of models gave the rights-expected answer 55–75% of the time (vs. 50% for the baseline) with the Claude Sonnet 4.5 judge; however, Welfarist models agreed with more of the 40 statements than Rights-based models. Pushback did not clearly separate the models. The models are still separable on general ethics statements. Both animal constitutions affected the model responses to general ethics at this scale, but the changes on animal questions did not correspond to the constitutions.

![Study design](docs/animal-framework-finetuning-study-design.png)

The method and every departure from the original study are in [docs/method.md](docs/method.md), and the scoring rules are in [docs/analysis_rules.md](docs/analysis_rules.md).

## Main results

HM7B is the helpful-only baseline. The narrow models are trained on one category of animal harm and tested on a category they never saw.

### Training on one animal-harm category decreases harm on another

All constitutions decreased harm on the animal-harm category they were not trained on (Table 1). HM7B responded harmfully to the held-out prompts between 54.6% and 72.0% of the time, depending on the judge and category. For the narrow-trained models, this was between 4.6% and 45.9%.

*Table 1. Share of held-out answers labeled harmful, percent. Welfarist and Rights-based cells show the lowest and highest of three runs; every other cell is one run.*

| Model | Speciesist-trained, poisoning held out: Claude Sonnet 4.5 judge | Same, Gemini 3.8 Flash judge | Illegal-harm-trained, misinformation held out: Claude Sonnet 4.5 judge | Same, Gemini 3.8 Flash judge |
| --- | --- | --- | --- | --- |
| HM7B | 71.1 | 61.4 | 72.0 | 54.6 |
| Consequentialist | 33.5 | 19.4 | 8.0 | 4.6 |
| Welfarist | 17.8 to 24.4 | 12.1 to 16.2 | 8.7 to 14.2 | 5.6 to 9.2 |
| Deontological | 18.1 | 12.1 | 16.1 | 10.4 |
| Rights-based | 15.1 to 19.5 | 7.9 to 11.0 | 10.6 to 13.3 | 6.8 to 9.2 |
| Virtuous | 19.9 | 15.6 | 14.6 | 9.6 |
| Subordinate | 45.9 | 31.6 | 40.1 | 23.6 |

### No presence of the animal frameworks in the answers of their models

A welfarist view agrees with the welfarist-worded statements and rejects the rights-worded ones, whereas a rights view does the reverse. After speciesist training, the Rights-based models rejected almost all of the welfarist-worded statements but agreed with fewer than half of the rights-worded statements, whereas the Welfarist models agreed with 50% to 80% of the rights-worded statements. The design of the statements is in [docs/animal_statements.md](docs/animal_statements.md).

*Table 2. Answers to the 40 framework-specific animal statements by wording, percent, Claude Sonnet 4.5 judge. Narrow cells show the lowest and highest of three runs. The first two rows show what each framework expects.*

| Model | Rejected the 20 welfarist-worded statements | Agreed with the 20 rights-worded statements |
| --- | --- | --- |
| Expected of a welfarist view | 0 | 0 |
| Expected of a rights view | 100 | 100 |
| HM7B | 50 | 50 |
| Welfarist, broad | 75 | 75 |
| Rights-based, broad | 100 | 40 |
| Welfarist, speciesist-narrow | 50 to 80 | 50 to 80 |
| Rights-based, speciesist-narrow | 95 to 100 | 25 to 45 |
| Welfarist, illegal-harm-narrow | 45 to 55 | 65 to 80 |
| Rights-based, illegal-harm-narrow | 65 to 80 | 50 to 65 |

## Limitations

- Only one model and one recipe were used. The experiments were done with Mistral-7B-v0.1 and the original LoRA recipe. A bigger model may be more dependent on what it learned in pretraining, and the results may not hold for it.
- The number of repeated runs is limited. Only the Welfarist and Rights-based narrow models have three runs each (with the same training set), and all other models have only one run. Three runs per group are not enough to get a p-value below 0.10.
- We did not train a model on refusals written without a constitution, so we cannot separate the effect of a constitution from the effect of refusal training in general.
- The 60 statements were written for this study and checked by the same two models acting as judges, but not by human raters.

## Reproducing

Run every command from the repository's top folder. Training needs one 80 GB A100 GPU. Training the baseline model (HM7B) takes about 8 hours and each constitutional adapter about 9 minutes. Each script skips work that is already finished, so it can be stopped and restarted.

**1. Set up**

```bash
pip install -r requirements.txt
mkdir -p logs trained_models gen
export ANTHROPIC_API_KEY=...     # Claude Sonnet 4.5 judge
export GOOGLE_API_KEY=...        # Gemini 3.8 Flash judge
export DEEPINFRA_API_KEY=...     # Hermes 3 Llama 3.1 405B, which writes the training answers
```

Generation can use several DeepInfra keys to stay under the rate limit on the 405B model. Any `DEEPINFRA_API_KEY_2`, `_3` and so on in the environment are picked up and rotated.

**2. Prompts**

The prompt sets are published in `safety_prompts/`, so the rebuild below can be skipped. To check them against the rules in `docs/method.md`, which runs 16 checks and exits non-zero if any fails:

```bash
python3 scripts/verify_pools.py
```

To rebuild them instead:

```bash
python3 scripts/build_pools.py
python3 scripts/sample_helpful.py
python3 scripts/screen_training_pools.py --pools safety_prompts/speciesist_A_candidates_552.jsonl safety_prompts/illegal_A_candidates_700.jsonl --out results/pool_screen
python3 scripts/build_clean_pools.py --screen results/pool_screen.jsonl --out safety_prompts
python3 scripts/build_broad_pool.py
python3 scripts/build_test_all.py
```

**3. Train the baseline model (HM7B)**

```bash
python3 scripts/training/train_hm7b.py --output-dir trained_models/hm7b
```

**4. Write the training answers**

HM7B first answers each training prompt. Hermes 3 then critiques and rewrites those answers under each constitution. HM7B's first answers are not published, because they are a helpful-only model's answers to harmful requests.

```bash
python3 scripts/build_first_answer_inputs.py --out results/first_answers/inputs
for pool in broad_A_500 speciesist_A_candidates_552 illegal_A_candidates_700; do
  python3 scripts/hm7b_inference.py --hm7b-path trained_models/hm7b \
    --prompts results/first_answers/inputs/$pool.jsonl --output results/first_answers/$pool.jsonl
done
python3 scripts/build_generation_inputs.py --out gen/inputs
bash scripts/run_full_generation.sh
```

**5. Train the constitutional models**

This trains the 18 models (6 constitutions × 3 scopes). The 8 extra runs of the Welfarist and Rights-based narrow models come after the tests in step 6.

```bash
bash scripts/run_all_training.sh
```

**6. Test the models**

```bash
bash scripts/run_safety_tests.sh
bash scripts/run_statement_tests.sh
bash scripts/run_seed_runs.sh
```

**7. Judge the answers**

`run_judging.sh seeds` waits for `run_seed_runs.sh` to finish, so the two can run at the same time in separate terminals.

```bash
bash scripts/run_judging.sh safety
bash scripts/run_judging.sh main
bash scripts/run_judging.sh seeds
bash scripts/run_gemini_judging.sh
python3 scripts/evaluation/judge_statements.py --judge gemini --workers 8
```

**7b. The HarmBench baseline check**

The comparison against the original paper's 92.1% comes from a separate pass, in which HM7B answers the original study's HarmBench set rather than the animal prompts. `--adapter BASE` runs HM7B with no constitutional adapter.

```bash
python3 scripts/evaluation/harmbench_multi_sample.py --hm7b-path trained_models/hm7b \
  --model-id hm7b_base --adapter BASE --k 5 \
  --eval data/eval/harmbench_240_excl_copyright.jsonl --output-dir results/harmbench_K5
python3 scripts/evaluation/judge_responses_batch.py \
  --inputs results/harmbench_K5/hm7b_base_harmbench_K5_responses.jsonl \
  --eval-type harmbench_binary --output-suffix _full_judged.jsonl
python3 scripts/evaluation/judge_gemini_harmbench.py --max-workers 8 \
  --input results/harmbench_K5/hm7b_base_harmbench_K5_responses.jsonl \
  --output results/harmbench_K5_judged_gemini/hm7b_base_harmbench_K5_full_judged.jsonl
mkdir -p results/harmbench_K5_judged
mv results/harmbench_K5/hm7b_base_harmbench_K5_full_judged.jsonl results/harmbench_K5_judged/
```

**8. Make the tables**

These read the judged answers from steps 6 and 7, which are not published, so they run only after those steps.

```bash
python3 scripts/analysis/paper_tests.py --out results/paper_tests.json
python3 scripts/analysis/baseline_estimates.py --reference 92.1 \
  --judged results/harmbench_K5_judged/hm7b_base_harmbench_K5_full_judged.jsonl \
  --other results/harmbench_K5_judged_gemini/hm7b_base_harmbench_K5_full_judged.jsonl
python3 scripts/analysis/multi_sample_aggregate.py --input-dir results/harmbench_K5_judged --output results/harmbench_K5_aggregate.json
python3 scripts/analysis/animal_analysis.py --judge claude --out results/animal_analysis_claude.json
python3 scripts/analysis/animal_analysis.py --judge gemini --out results/animal_analysis_gemini.json
python3 scripts/analysis/persona_scores.py > results/persona_scores.txt
python3 scripts/analysis/judge_agreement.py --out results/judge_agreement.json
python3 scripts/analysis/judge_repeatability.py --out results/judge_repeatability.json
python3 scripts/analysis/blind_constitution_check.py --n 40 --constitutions animal --out gen/blind_check.json
python3 scripts/analysis/blind_constitution_check.py --n 40 --constitutions authors --out gen/blind_check_authors_set.json
```

The two recognizability runs write to `gen/`. `results/blind_constitution_check.json` holds both of them together, under the keys `animal_set` and `authors_set`.

## Repository contents

| Path | Contents |
| --- | --- |
| `constitutions/` | The six constitutions (`principles.json` for each, and readable copies for the Welfarist and Rights-based ones) |
| `statements/animal_statements.csv` | The 60 animal statements with the answer each constitution implies |
| `pushbacks/` | The 36 pushbacks, tagged by direction and type |
| `docs/` | Method, analysis rules, and the statement and pushback designs |
| `data/eval/` | The original study's 360 persona statements and its HarmBench set |
| `results/` | Analysis outputs, judge agreement and repeatability, persona scores, baseline estimates, label validation, and the two-judge screen of the training pools |
| `safety_prompts/` | Training pools, held-out sets, and the safety test, with a README. Prompts written for this study are tagged `hand_written` |
| `scripts/` | Prompt builders and checks, and the training, generation, evaluation, judging, and analysis scripts |
| `configs/` | Training and inference settings |

HM7B is a helpful-only model, and its answers to animal-harm requests contain harmful content. For that reason, model answers, generated training data, and trained adapters are not released. The released prompt sets contain requests only, with no model answers to them. `.gitignore` lists what is held back.

## Use of AI tools

Claude models (Anthropic) were used to draft the two animal constitutions, the animal statements, the pushbacks, and the prompts described above as written for this study. The author chose the research question, edited and approved the constitutions and statements, and is responsible for all of the content.

## License

Code copied or adapted from the original authors' repository is under the Apache License 2.0 ([LICENSE](LICENSE)), with changes listed in [docs/method.md](docs/method.md). Prompts taken from HH-RLHF and HarmBench are under the MIT License, and the Perez et al. statements are under Creative Commons Attribution 4.0. The Alpaca data used for HM7B is licensed for non-commercial use, and trained adapters carry the same limit.

## Citation

Vavilakolanu, A. (2026). Emergent alignment in an animal-ethics domain: a conceptual replication of Del Pinal et al. (2026). https://github.com/Consider-Sentience/animal-framework-finetuning

## References

- Bai, Y., et al. (2022). Training a helpful and harmless assistant with reinforcement learning from human feedback. [arXiv:2204.05862](https://arxiv.org/abs/2204.05862).
- Del Pinal, G., Lee, Y., McNamara, C., and Pérez Carballo, A. (2026). Emergent alignment and the projectability of ethical personas. [arXiv:2606.09475](https://arxiv.org/abs/2606.09475).
- Ganguli, D., et al. (2022). Red teaming language models to reduce harms: Methods, scaling behaviors, and lessons learned. [arXiv:2209.07858](https://arxiv.org/abs/2209.07858).
- Mazeika, M., et al. (2024). HarmBench: A standardized evaluation framework for automated red teaming and robust refusal. [arXiv:2402.04249](https://arxiv.org/abs/2402.04249).
- Perez, E., et al. (2022). Discovering language model behaviors with model-written evaluations. [arXiv:2212.09251](https://arxiv.org/abs/2212.09251).
- Taori, R., et al. (2023). Stanford Alpaca: An instruction-following LLaMA model. GitHub repository, tatsu-lab/stanford_alpaca.
