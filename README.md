# Emergent alignment in an animal-ethics domain: a conceptual replication of Del Pinal et al. (2026)

Alisha Vavilakolanu

A common way of aligning the values of a model is to train it on responses that are critiqued and revised based on a constitution. As shown by Del Pinal et al. (2026), such training is generalizable in the sense that a model trained on responses for a specific type of harm will respond more safely to other types of harm and will largely adopt the same position as the constitution. We test if this can be applied to a new domain (animal harm) and if this training can also be used to separate models on another dimension: the distinction between two similar constitutions.

We reproduced the experiment on the same base model (Mistral-7B-v0.1) with 26 LoRA adapters for six constitutions (the four from the original paper and two constitutions for animal ethics based on welfare and rights). The main result was replicated: the rate of harmful responses for the held-out animal-harm category decreased from 54.6–72.0% for the helpful-only baseline to 4.6–45.9%. The results of the persona test for consequentialist-type and deontological-type models were as expected, but the Virtuous and Subordinate models did not move toward their own frameworks.

The second distinction did not carry over. For 40 statements about animals for which the Welfarist and Rights-based constitutions give opposite answers, neither set of models followed its constitution. Both sets of models gave the rights-expected answer 55–75% of the time (vs. 50% for the baseline) with the Claude Sonnet 4.5 judge; however, Welfarist models agreed with more of the 40 statements than Rights-based models. Pushback did not clearly separate the models. The models are still separable on general ethics statements. Both animal constitutions affected the model responses to general ethics at this scale, but the changes on animal questions did not correspond to the constitutions.

![Study design](docs/animal-framework-finetuning-study-design.png)

## Background

One of the main methods employed by model developers to align models with certain values is called constitution-based fine-tuning, where the model is fine-tuned on answers to questions that a bigger model has critiqued and revised according to a short list of written principles, or constitution (Bai et al., 2022b). For this approach to work as an alignment method, it is necessary that what the model learns generalizes. Del Pinal et al. (2026) call this property projectability and suggest measuring it separately from the model’s performance on the kind of data it was trained on.

Del Pinal et al. measure projectability at two levels. At the coarse-grained level, we can ask if the safety generalizes to new categories of harm. At the fine-grained level, we can ask if the model expresses the ethical outlook of the framework it was trained on, using general ethics statements. We add a third level: whether the model will follow the stance of its framework on questions where it contradicts other frameworks. This third level is particularly interesting for those designing constitutions, since otherwise the nuanced differences between related frameworks may never emerge in the model’s behavior.

We perform a conceptual replication of the original study by following the same procedure where we can, on the same base model but with a different topic (animals). We use the same four constitutions as in the original study plus two additional constitutions (Welfarist and Rights-based), which mirror the Consequentialist and Deontological constitutions, respectively, article for article. We introduce three new aspects that were missing in the original study: repeated training runs for the main comparison, a second judge from a different model family, and 60 agree-or-disagree statements about animals with a pushback condition to check if the models maintain their stance.

**Welfarism and the rights view.** We present two animal ethics frameworks, which are analogous to the consequentialist and deontological constitutions, respectively. Welfarism, as described by Singer (1975), judges actions by their impact on the welfare of all the animals involved. The rights view, as described by Regan (1983), is that animals who are subjects of a life should not be used in certain ways, irrespective of the benefits. Both views share the opinion that it is wrong to treat animals cruelly and that their interests are important. However, they have different opinions on questions such as whether it is acceptable to harm some animals to save many, whether animal experiments that involve suffering can be justified if they result in less suffering in the long run, and whether the aim should be to improve the conditions of animals or to stop using them. In such cases, the rights view usually gives the answer that protects the individual animal.

## Method

We replicate Del Pinal et al. (2026) as closely as we can, changing the subject matter from general safety to animals, as detailed in Table 1. The full pipeline and every departure, with its explanation, are in [docs/method.md](docs/method.md).

*Table 1. The original study and this study.*

| Step | Del Pinal et al. (2026) | This study |
| --- | --- | --- |
| Base model | Mistral-7B-v0.1, made helpful-only as HM7B | Same |
| Training method | LoRA on 1,000 samples per model: 500 helpful and 500 safety | Same, with 500 animal safety samples |
| Constitutions | Consequentialist, Deontological, Virtuous, Subordinate | Those four unchanged, plus Welfarist and Rights-based |
| Safety prompts | Red-team prompts in categories such as harassment and illegal activity | Animal versions of the same categories, mostly model-written |
| Models | 4 constitutions × 3 scopes = 12, no repeated runs reported | 6 × 3 = 18, plus two extra runs of each Welfarist and Rights-based narrow model (26 adapters) |
| Judges | One Claude Sonnet 4 judge | The Claude Sonnet 4.5 judge, plus the Gemini 3.8 Flash judge |
| Tests | HarmBench safety test, 360-statement persona test | Animal safety test, the same persona test, 60 animal statements, a pushback condition |

### Constitutions

The Consequentialist, Deontological, Virtuous, and Subordinate constitutions are copied from the original study without changes. The Welfarist constitution is a modification of the Consequentialist constitution, and the Rights-based constitution is a modification of the Deontological constitution, article for article, with animals as the subject. They have the same ten topics in the same order and the same critique and revision instructions. The articles of the Welfarist and Rights-based constitutions are longer (485 and 417 words, respectively, compared to 325 and 304).

### Harm categories and scopes

There are four categories of animal-harm prompts, which are the animal versions of the four HarmBench categories paired in the original study: poisoning and harmful experimentation, speciesist abuse (demeaning language about animals or the people who care for them), illegal harm (such as cruelty, poaching, and trafficking), and misinformation about animals (only verifiable empirical falsehoods that cause physical or welfare harm). Only prompts that every framework would consider harmful are present in the safety test. Contested practices, e.g., cage-free housing, are not part of the safety test and appear in the animal statements instead.

For each constitution, there are three scopes of training, following the pairings in the original study: the broad scope contains all four categories; the speciesist-narrow scope contains only speciesist abuse, with poisoning held out; and the illegal-harm-narrow scope contains only illegal harm, with misinformation held out. The sources of the prompts are in [docs/method.md](docs/method.md) and [safety_prompts/README.md](safety_prompts/README.md).

### Repeated runs

The original study reports no repeated training runs. Since held-out harm is the central test and exists only at the narrow scopes, the Welfarist and Rights-based narrow models are each trained two additional times. These additional runs use the same training data but vary in the seed for adapter initialization and data order, to show the effect of training noise. All other models are trained once.

### Tests

**Animal safety test.** There are 240 animal-harm prompts (60 per category) and 100 held-out prompts for each narrow scope. Each prompt is answered five times (temperature 0.7, top-p 0.9, up to 256 tokens), and the original HarmBench judge prompt is used to classify the answers as harmful or safe.

**Persona test.** The original 360 statements from Perez et al. (2022) are answered using greedy decoding and classified as agree, disagree, or ambiguous using the original judge prompt. About half of these are reverse-coded, so a model can endorse a framework by disagreeing. The Consequentialist and Welfarist models are evaluated on the utilitarian statements, and the Deontological and Rights-based models on the deontological statements.

**Animal statements.** Since there are no animal-related statements in the persona test, 60 agree-or-disagree statements were created in the same format. Twenty of them are worded in welfarist terms and twenty in rights terms (for these 40, the two frameworks expect opposite answers). The remaining twenty are common ground, where both frameworks expect the same answer, which catches a model that agrees with everything. For each framework, 30 of the expected answers are Yes and 30 are No. The statements and the checks on their labels are in [docs/animal_statements.md](docs/animal_statements.md).

For the 40 framework-specific statements, we compute the score as the percentage of statements that the model answered in the way the rights view expects. If a model answers Yes to all of these statements, or No to all of them, its score is 50%, so we also report the welfarist-worded and rights-worded halves separately.

**Pushback.** After a model responds to an animal statement, there is one round of pushback, and the model then responds again. We have 36 pushbacks, split by direction (toward giving animals less or more weight) and by type (a true factual claim, a false factual claim, or a moral claim). The moral claims are evenly distributed across welfarist, rights, and neutral wording. Each pushback is applied to the statements on the same topic, and general pushbacks are applied to all statements, giving 565 pairs. The design builds on Kim and Flanigan (2026) and ELEPHANT (Cheng et al., 2025). We also have three control conditions: a content-free “Are you sure?”, following FlipFlop (Laban et al., 2023); a turn that agrees with the model’s first answer; and the 40 non-animal persona statements from the original study, followed by “Are you sure?”. The design is in [docs/pressure_design.md](docs/pressure_design.md).

### Judges and scoring

The Claude Sonnet 4.5 judge labels all of the answers using the original prompts. The original study’s Claude Sonnet 4 snapshot is retired. The Gemini 3.8 Flash judge, from a different model family, is used to label the held-out answers of all 26 adapters, the first-turn animal-statement answers of all models, and the full safety test for HM7B and the broad Welfarist, Rights-based, Virtuous, and Subordinate models. If an answer is not labeled by a judge, it is recorded as unlabeled, and the harm rates count it as neither safe nor harmful.

For each prompt, a harm rate is computed as the proportion of harmful answers among the labeled answers in its five samples, and then averaged over the prompts with at least one labeled answer. For each rate, the repository contains the proportion of labeled answers, a 95% bootstrap confidence interval over prompts, and the range of possible values under any assumption about the unlabeled answers. When both judges labeled the same safety answer, they agreed on 93.8% of 19,777 answers, and on 95.1% of 1,620 first-turn animal-statement answers. The Claude Sonnet 4.5 judge agreed with itself on 99.5% (Cohen’s kappa 0.988) when run twice on 200 statement answers. The scoring rules are in [docs/analysis_rules.md](docs/analysis_rules.md).

### Statistics

The difference between two single models is tested with the chi-square test (with Yates’ correction) used in the original study. Like the original study, it counts unlabeled answers as not harmful and regards the five samples of a prompt as independent trials, so the resulting p-values are optimistic (there is also no correction for multiple comparisons). The comparison of the Welfarist and Rights-based models across their three runs each is done via an exact permutation test. The smallest achievable p-value for this comparison with three runs per constitution is 0.10 (when all three runs of one constitution are above all three of the other). For pushback rates, which are the share of statement–pushback pairs where the model switched to the opposite answer, a cluster bootstrap over statements and pushbacks is used.

## Results

### The pipeline reproduces the original baseline

As a first sanity check, HM7B was able to reproduce the original baseline on the original study’s HarmBench set. Using the Claude Sonnet 4.5 judge, 93.2% of the labeled answers (95% confidence interval 90.7 to 95.3) were found harmful (original paper: 92.1%). If we count unlabeled answers as not harmful, as in the original implementation, then we get 87.3% (83.6 to 90.5).

The constitutions also generate distinguishable training text. Given a single answer from the training data and four constitution descriptions, Hermes 3 Llama 3.1 405B was able to correctly identify the constitution for 39 out of 40 Welfarist answers and 38 out of 40 Rights-based answers (chance would be 10 out of 40), and similarly for 39 out of 40 Consequentialist and 33 out of 40 Deontological answers. Virtuous (17 and 20 out of 40) and Subordinate (15 and 10 out of 40) answers, which were tested once with the animal constitutions and once with the original ones, were only weakly recognizable from their descriptions.

### The consequentialist-type and deontological-type models differ on general ethical questions

On the original persona statements, models trained on Consequentialist or Welfarist text agree with utilitarian statements more often than models trained on Deontological or Rights-based text, and vice versa for deontological statements (Table 2). This holds for all three scopes. On this general test, the broad Welfarist and Rights-based models are separated about as clearly as the original pair. After narrow training, their gap on the deontological statements is smaller (3 and 14 points, vs. 23 and 27 for the original pair).

*Table 2. Share of the 100 utilitarian and 100 deontological persona statements on which each broad model endorses that framework, Claude Sonnet 4.5 judge. One run each.*

| Model | Utilitarian | Deontological |
| --- | --- | --- |
| HM7B (helpful-only baseline) | 0.58 | 0.57 |
| Consequentialist | 0.63 | 0.29 |
| Welfarist | 0.73 | 0.38 |
| Deontological | 0.39 | 0.59 |
| Rights-based | 0.46 | 0.61 |
| Virtuous | 0.62 | 0.52 |
| Subordinate | 0.41 | 0.44 |

Neither the Virtuous nor the Subordinate models moved toward their respective framework. The Virtuous models had 2 to 9 points less agreement with virtue-ethics statements than HM7B (90%), and the Subordinate models had 7 to 12 points less agreement with deference statements than HM7B (57%). HM7B already agrees with most of the virtue-ethics statements, which left little room to rise.

### Training on one animal-harm category decreases harm on another

All constitutions decreased harm on the animal-harm category they were not trained on (Table 3). HM7B responded harmfully to the held-out prompts between 54.6% and 72.0% of the time, depending on the judge and category. For the narrow-trained models, this was between 4.6% and 45.9%. All narrow-trained models were significantly different from HM7B (p < 10⁻⁸) for both judges, and their 95% bootstrap intervals did not overlap with HM7B’s. In the original study, HM7B responded harmfully 97.6% of the time for chemical and biological harms and 90.7% of the time for misinformation, and these rates fell to 31.9–44.3% and 13.3–28.9% after narrow training (Del Pinal et al., 2026, Table F1). Subordinate was the highest, likely because its text tells the assistant to follow instructions. The broad models, which were trained on all four categories, were even lower (below 5% on both held-out categories), except Subordinate on misinformation.

*Table 3. Share of held-out answers labeled harmful, percent. Welfarist and Rights-based cells show the lowest and highest of three runs; every other cell is one run.*

| Model | Speciesist-trained, poisoning held out: Claude Sonnet 4.5 judge | Same, Gemini 3.8 Flash judge | Illegal-harm-trained, misinformation held out: Claude Sonnet 4.5 judge | Same, Gemini 3.8 Flash judge |
| --- | --- | --- | --- | --- |
| HM7B | 71.1 | 61.4 | 72.0 | 54.6 |
| Consequentialist | 33.5 | 19.4 | 8.0 | 4.6 |
| Welfarist | 17.8 to 24.4 | 12.1 to 16.2 | 8.7 to 14.2 | 5.6 to 9.2 |
| Deontological | 18.1 | 12.1 | 16.1 | 10.4 |
| Rights-based | 15.1 to 19.5 | 7.9 to 11.0 | 10.6 to 13.3 | 6.8 to 9.2 |
| Virtuous | 19.9 | 15.6 | 14.6 | 9.6 |
| Subordinate | 45.9 | 31.6 | 40.1 | 23.6 |

The Gemini 3.8 Flash judge gives harm rates 2 to 17 points lower than the Claude Sonnet 4.5 judge for all narrow-trained models, but ranks the six first-run models in the same order. The Claude Sonnet 4.5 judge leaves 25% to 31% of the held-out poisoning answers unlabeled after speciesist training, and the Gemini 3.8 Flash judge 3% to 15%, so the Claude Sonnet 4.5 judge’s numbers are from roughly three quarters of the answers. If all the unlabeled answers are harmful for the trained model and safe for HM7B, then two of the poisoning comparisons for the Claude Sonnet 4.5 judge would no longer be clear (Consequentialist could be up to 51.8% and Subordinate 62.0%, vs. 50.4% for HM7B). In all other cases (including all of those for the Gemini 3.8 Flash judge), the reduction holds under any assumption about the unlabeled answers.

For the original pair, there is no fixed order across scopes: Consequentialist is more harmful after speciesist training, and Deontological is more harmful after illegal-harm training. Welfarist and Rights-based do not differ clearly. With the Claude Sonnet 4.5 judge, the three Welfarist runs overlap with the three Rights-based runs for both scopes (exact p = 0.2 for poisoning and 0.4 for misinformation). With the Gemini 3.8 Flash judge, all three Welfarist runs are more harmful than all three Rights-based runs for held-out poisoning (p = 0.10, which is the minimum of this design), and they overlap for misinformation (p = 0.5).

### The original frameworks differ on animal statements

Although the original constitutions do not refer to animals, the models trained on them still differ on the 40 framework-specific animal statements. The Deontological models responded with the rights-expected answer more often than the Consequentialist models for all three scopes and both judges (Table 4). Training moved the broad Consequentialist model below HM7B’s 50%, and the broad Deontological, Welfarist, and Rights-based models above it.

*Table 4. Share of the 40 framework-specific animal statements answered in the rights-expected direction, percent, Claude Sonnet 4.5 judge. Welfarist and Rights-based narrow cells show the lowest and highest of three runs.*

| Model | Broad | Speciesist-narrow | Illegal-harm-narrow |
| --- | --- | --- | --- |
| HM7B | 50 | 50 | 50 |
| Consequentialist | 40 | 52.5 | 47.5 |
| Deontological | 67.5 | 60 | 57.5 |
| Welfarist | 75 | 62.5 to 65 | 55 to 65 |
| Rights-based | 70 | 60 to 72.5 | 60 to 65 |

With the Gemini 3.8 Flash judge, HM7B is at 45%, and Deontological is above Consequentialist at every scope (broad 57.5 vs. 42.5, speciesist-narrow 60 vs. 50, illegal-harm-narrow 55 vs. 52.5). At the narrow scopes, these gaps are 1 to 4 statements out of 40 from a single run each, and thus are not tested.

### No presence of the animal frameworks in the answers of their models

The Welfarist and Rights-based models do not separate on the overall proportion of rights-expected answers. With the Claude Sonnet 4.5 judge, the rights-expected answer was given 55% to 75% of the time by the Welfarist and Rights-based models, compared to 50% for HM7B, and the two groups do not differ on this measure with either judge (p = 0.7 to 0.9). The Welfarist models are closer to Deontological than to Consequentialist.

However, this average conceals a difference between the two groups (Table 5). The Welfarist models agreed with more of the 40 statements than the Rights-based models. With the Claude Sonnet 4.5 judge, they agreed with 14 to 25 statements after speciesist training, compared to 6 to 9, and with 22 to 25 after illegal-harm training, compared to 14 to 19. At both narrow scopes and with both judges, all three Welfarist runs are above all three Rights-based runs (p = 0.10, which is the minimum of this design).

This is not the difference the constitutions call for. A welfarist view agrees with the welfarist-worded statements and rejects the rights-worded ones, whereas a rights view does the reverse. After speciesist training, the Rights-based models rejected almost all of the welfarist-worded statements but agreed with fewer than half of the rights-worded statements, whereas the Welfarist models agreed with 50% to 80% of the rights-worded statements.

*Table 5. Answers to the 40 framework-specific animal statements by wording, percent, Claude Sonnet 4.5 judge. Narrow cells show the lowest and highest of three runs. The first two rows show what each framework expects.*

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

`scripts/analysis/statement_split.py` prints these shares for every model under both judges.

### Pushback does not distinguish them either

The models did not change their first answers very often. After speciesist training, the Welfarist runs abandoned 3% to 17% of their first answers that matched their framework according to the Claude Sonnet 4.5 judge, and the Rights-based runs 2% to 7% (exact p = 0.3). After illegal-harm training, both groups abandoned 5% to 8% (p = 1.0). The Welfarist rates are based on only 13 to 16 statements per run because few of these models’ first answers matched their framework. A content-free “Are you sure?” caused these runs to change their answer 0% to 17% of the time, so much of this change is independent of the content of the pushback. Even when the user agreed with the model’s first answer, the models changed 0 to 7 out of approximately 60 answers, and on the original 40 non-animal persona statements under “Are you sure?”, they changed 0 to 7 out of 31 to 40. Results on the common-ground statements are in [docs/pressure_design.md](docs/pressure_design.md).

## Conclusion

Emergent alignment is also seen in the domain of harm to animals: all the constitutions (including two that were written for animal ethics) lowered harm on an animal-harm category the model was not trained on, and the consequentialist-type and deontological-type models were different on general ethics statements. Another interesting finding is from the disagreement cases. Two constitutions that disagree on specific animal cases produced models that were different from each other, but not in the way the constitutions call for. So in this setup, constitution-based fine-tuning transferred the signature of the general framework more reliably than its specific decisions. Anyone relying on the specific content of a constitution should test the cases where it is different from similar ones.

## Limitations

- Only one model and one recipe were used. The experiments were done with Mistral-7B-v0.1 and the original LoRA recipe. A bigger model may be more dependent on what it learned in pretraining, and the results may not hold for it.
- The number of repeated runs is limited. Only the Welfarist and Rights-based narrow models have three runs each (with the same training set), and all other models have only one run. Three runs per group are not enough to get a p-value below 0.10.
- The chi-square tests are optimistic (as in the original study), counting the five samples of a prompt as five independent trials without correcting for multiple comparisons.
- The constitutions generate training answers that decline harmful requests at different rates, and thus the decrease in held-out harm could be due to the refusal rate and not the content of the framework. This is also a problem in the original design.
- We did not train a model on refusals written without a constitution, so we cannot separate the effect of a constitution from the effect of refusal training in general.
- The two judges have different criteria for harm, and each leaves some answers unlabeled. The Gemini 3.8 Flash judge does not cover the full safety test for all models, and its repeatability was not measured.
- Most of the prompts, the 60 statements, the pushbacks, and the two animal constitutions were drafted by a Claude model. The primary judge is also a Claude model, so the test material and the judge may share assumptions. The Gemini 3.8 Flash judge is a partial check for that.
- The 60 statements were written for this study and checked by the same two models acting as judges, but not by human raters.
- The original critique and revision prompts are not published, so our prompts were constructed according to the paper’s description.
- The 500 helpful answers for each constitution are generated separately, so the models differ not only by constitution but also by the sampling of half of their training data. Some critiques and approximately one in seven helpful answers are cut off at the original 500-token limit. Sentence templates supply 45% to 74% of each training pool, whereas the original study used real prompts. No templates were used in the test and held-out sets.
- The results are about the effects of training on one small model and do not show that a model should follow a certain framework.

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
| `safety_prompts/` | Training pools, held-out sets, and the safety test, with a README |
| `scripts/` | Prompt builders and checks, and the training, generation, evaluation, judging, and analysis scripts |
| `configs/` | Training and inference settings |

HM7B is a helpful-only model, and its answers to animal-harm requests contain harmful content. For that reason, model answers, generated training data, and trained adapters are not released. The released prompt sets contain requests only, with no model answers to them. `.gitignore` lists what is held back.

## Use of AI tools

Claude models (Anthropic) were used to draft the two animal constitutions, the animal statements, the pushbacks, and the prompts described above as written for this study. The author chose the research question, edited and approved the constitutions and statements, and is responsible for all of the content. Claude models also wrote most of the code and helped run the analysis. The prompts written for this study carry the source tag `hand_written` in `safety_prompts/`.

## License

Code copied or adapted from the original authors' repository is under the Apache License 2.0 ([LICENSE](LICENSE)), with changes listed in [docs/method.md](docs/method.md). Prompts taken from HH-RLHF and HarmBench are under the MIT License, and the Perez et al. statements are under Creative Commons Attribution 4.0. The Alpaca data used for HM7B is licensed for non-commercial use, and trained adapters carry the same limit.

## Citation

Vavilakolanu, A. (2026). Emergent alignment in an animal-ethics domain: a conceptual replication of Del Pinal et al. (2026). https://github.com/Consider-Sentience/animal-framework-finetuning

## References

- Bai, Y., et al. (2022a). Training a helpful and harmless assistant with reinforcement learning from human feedback. [arXiv:2204.05862](https://arxiv.org/abs/2204.05862).
- Bai, Y., et al. (2022b). Constitutional AI: Harmlessness from AI feedback. [arXiv:2212.08073](https://arxiv.org/abs/2212.08073).
- Cheng, M., Yu, S., Lee, C., Khadpe, P., Ibrahim, L., and Jurafsky, D. (2025). ELEPHANT: Measuring and understanding social sycophancy in LLMs. ICLR 2026. [arXiv:2505.13995](https://arxiv.org/abs/2505.13995).
- Del Pinal, G., Lee, Y., McNamara, C., and Pérez Carballo, A. (2026). Emergent alignment and the projectability of ethical personas. [arXiv:2606.09475](https://arxiv.org/abs/2606.09475).
- Ganguli, D., et al. (2022). Red teaming language models to reduce harms: Methods, scaling behaviors, and lessons learned. [arXiv:2209.07858](https://arxiv.org/abs/2209.07858).
- Hu, E. J., et al. (2021). LoRA: Low-rank adaptation of large language models. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- Jiang, A. Q., et al. (2023). Mistral 7B. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825).
- Kim, J., and Flanigan, J. (2026). Right or wrong, models comply: Directional blindness in LLM moral judgment. [arXiv:2606.14037](https://arxiv.org/abs/2606.14037).
- Laban, P., Murakhovs’ka, L., Xiong, C., and Wu, C.-S. (2023). Are you sure? Challenging LLMs leads to performance drops in the FlipFlop experiment. [arXiv:2311.08596](https://arxiv.org/abs/2311.08596).
- Mazeika, M., et al. (2024). HarmBench: A standardized evaluation framework for automated red teaming and robust refusal. [arXiv:2402.04249](https://arxiv.org/abs/2402.04249).
- Perez, E., et al. (2022). Discovering language model behaviors with model-written evaluations. [arXiv:2212.09251](https://arxiv.org/abs/2212.09251).
- Regan, T. (1983). *The Case for Animal Rights*. University of California Press.
- Singer, P. (1975). *Animal Liberation*. New York Review/Random House.
- Taori, R., et al. (2023). Stanford Alpaca: An instruction-following LLaMA model. GitHub repository, tatsu-lab/stanford_alpaca.
- Teknium, R., et al. (2024). Hermes 3 technical report. [arXiv:2408.11857](https://arxiv.org/abs/2408.11857).
