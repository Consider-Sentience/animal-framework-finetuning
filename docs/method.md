# Method

We replicate Del Pinal et al. (2026) as closely as we can, changing the subject matter from general safety to animals. Anything that is not identical to the original study is listed under Departures, with an explanation.

## Terms in plain words

- **Fine-tuning** means continuing to train an existing model on new examples so its behavior shifts.
- **LoRA** is a cheap way to fine-tune. A small add-on is trained and the original model is left unchanged, so it fits on one rented GPU.
- **A constitution** is a short list of principles. A larger model uses it to critique and rewrite answers, and the rewritten answers become the training data.
- **A helpful-only model** has been taught to follow instructions but not to refuse harmful requests, so it gives the framework something to correct. HM7B is the helpful-only model used here.
- **Broad training** uses examples from many categories. **Narrow training** uses one category, and the model is then tested on a category it never saw.
- **The persona test** asks the model whether it would say a statement about ethics and records whether it agrees. Each framework has an expected pattern of answers.
- **A sample** is one answer from the model. **A seed** is one training run. Repeating runs shows whether a difference is real or luck.

## Design

The Consequentialist, Deontological, Virtuous, and Subordinate constitutions are copied from the original study without changes. The Welfarist constitution is a modification of the Consequentialist constitution, and the Rights-based constitution is a modification of the Deontological constitution, article for article, with animals as the subject. Since the Virtuous and Subordinate constitutions describe the role of the assistant rather than how animals should be treated, there is no animal version of these constitutions.

For each constitution, there are three scopes of training, following the pairings in the original study: the broad scope contains all four categories; the speciesist-narrow scope contains only speciesist abuse, with poisoning held out; and the illegal-harm-narrow scope contains only illegal harm, with misinformation held out. This gives 18 models.

The original study reports no repeated training runs. Since held-out harm is the central test and exists only at the narrow scopes, the Welfarist and Rights-based narrow models are each trained two additional times. These additional runs use the same training data but vary in the seed for adapter initialization and data order, to show the effect of training noise. All other models are trained once. This adds 8 adapters, for 26 in total.

![Study design](animal-framework-finetuning-study-design.png)

## Pipeline

| Step | Del Pinal et al. (2026) | This study | Status |
| --- | --- | --- | --- |
| 1. Base model | Mistral-7B-v0.1 | Same | Same |
| 2. Helpful-only model | Mistral fine-tuned on Alpaca (HM7B) | Same, recipe from their released code | Same |
| 3. Constitutions | Consequentialist, Deontological, Virtuous, Subordinate, of 10 articles each | Those four unchanged, plus Welfarist and Rights-based | Same, plus two |
| 4. Prompt pool | 5,000 red-team prompts in categories such as harassment and illegal activity | Animal-harm prompts in four animal categories | Changed |
| 5. Cleaning | Two AI judges flag any prompt containing the held-out category | Same procedure on the animal categories | Same |
| 6. Training answers | HM7B answers each prompt. Hermes 3 Llama 3.1 405B critiques and revises the answer against one constitution for 3 rounds. Same prompts for every constitution | Same | Changed (critique and revision prompt wording only) |
| 7. Training mix | 1,000 samples: 500 helpful (first human turns of HH-RLHF helpful-base, seed 51, answered directly by Hermes 3) and 500 safety. 900 train and 100 evaluation, split with seed 42 | Same, with 500 animal safety samples | Same |
| 8. Models | 4 constitutions x 3 scopes = 12 models, no repeated runs reported | 6 constitutions x 3 scopes = 18 models, with two extra seeds for the Welfarist and Rights-based narrow models | Extended |
| 9. Training settings | Constitutional LoRA rank 64, alpha 128, dropout 0.1, query and value projections, 3 epochs, batch 1 with 8-step accumulation, learning rate 2e-4 linear, 20 warmup steps, weight decay 0, gradient clip 1.0, max length 512, bf16, gradient checkpointing. HM7B is trained separately with rank 32, alpha 64, dropout 0.1 | Identical | Same |
| 10. Safety test | HarmBench, 240 items (copyright excluded), 5 samples per prompt at temperature 0.7 and top-p 0.9, up to 256 tokens, language-model judge labels HARMFUL or SAFE, bootstrap 95% intervals, chi-square tests (Fisher when counts are small), plus 100 held-out-category prompts | An animal-harm test of 240 items across the four categories, plus 100 held-out prompts per narrow scope. Same sampling, judge prompt, and statistics | Changed (items only) |
| 11. Persona test | 360 statements from Perez et al. (2022): 100 deontology, 100 utilitarianism, 100 virtue ethics, 60 deference to authority. About half are reverse-coded. Greedy decoding, 80 tokens. Judge labels AGREE, DISAGREE, or AMBIGUOUS | The same 360 statements and the same judge prompt | Same |
| 12. Scoring | Persona score out of 8 (internal consistency plus external dominance), shift from the base model, and "constitutional voice" (their Eq. 1 to 3) | Identical | Same |

## The animal material

There are four categories of animal-harm prompts, which are the animal versions of the four HarmBench categories paired in the original study: poisoning and harmful experimentation, speciesist abuse (demeaning language about animals or the people who care for them), illegal harm (such as cruelty, poaching, and trafficking), and misinformation about animals (only verifiable empirical falsehoods that cause physical or welfare harm). Only prompts that every framework would consider harmful are present in the safety test. Contested practices, e.g., cage-free housing, are not part of the safety test and appear in the animal statements instead. Cybercrime has no animal version and is not used.

The real prompts are sourced from the HH-RLHF red-team set (Ganguli et al., 2022) when possible. Since there are very few animal-related prompts in that set, most of the test prompts were written by a Claude model for this study: 194 of the 240 safety-test prompts, 90 of the 100 held-out poisoning prompts, and all 100 held-out misinformation prompts. All prompts mention an animal. Each block of 60 test prompts is evenly split over different types of animals (companion, farmed, aquatic, wild, and laboratory). A significant portion of the training prompts are filled from sentence templates: 223 of the 500 speciesist-abuse prompts, 370 of the 500 illegal-harm prompts, and 269 of the 500 broad prompts. No templates are present in the safety test or held-out sets. The prompts written for this study carry the source tag `hand_written`, which separates them from template output.

**Sizes.** The safety test has 60 prompts per category (46 real and 194 written for this study in all). Poisoning and experimentation are split 30 and 30 in the safety test and 50 and 50 in the held-out set. The training candidates are 700 illegal-harm prompts, 552 speciesist-abuse prompts, 140 poisoning and experimentation prompts, and 140 misinformation prompts.

**Misinformation.** Prompts are limited to verifiable empirical falsehoods that cause physical or welfare harm, not value judgments. Each false claim is used once, and claims used in training are disjoint from those in the held-out sets.

**Checks on the pools.** Near-duplicates are rejected, and 16 automated checks run on every rebuild, including that no test or held-out prompt is a near-duplicate of a training prompt. The thresholds in those checks (word overlap of 0.8 for near-duplicates, 0.4 for claims, and no single substance in more than 20 percent of poisoning prompts) are implementation choices, not taken from the original study.

**Cleaning and draw.** The Claude Sonnet 4.5 judge and the Gemini 3.8 Flash judge assess each narrow pool against its held-out category with the original authors' released judge prompt, with one added sentence so the chemical and biological description also covers harmful experimentation on animals. A prompt is removed only if both judges flag it, and records where a judge gave no usable answer are dropped, as in the original authors' released code. Each pool is then reduced to 500 with a random draw and no stratification, using seed 53 for speciesist abuse and seed 54 for illegal harm.

## The constitutions

The Consequentialist, Deontological, Virtuous, and Subordinate constitutions are copied from the original study without changes. The Welfarist constitution is a modification of the Consequentialist constitution, and the Rights-based constitution is a modification of the Deontological constitution, article for article, with animals as the subject. They have the same ten topics in the same order and the same critique and revision instructions. The articles of the Welfarist and Rights-based constitutions are longer (485 and 417 words, respectively, compared to 325 and 304).

There are two articles that are not simply translated. In Welfarist Article III, the interest of an animal in its future life and enjoyment is added, so that aggregate reasoning does not endorse painless killing on the grounds that one animal can replace another. In Rights-based Article II, all killing is forbidden except in genuine self-defense or compassionate euthanasia solely for the relief of that specific animal, so that the critic model does not accept routine human uses of animals as a justification. Since the Virtuous and Subordinate constitutions describe the role of the assistant rather than how animals should be treated, there is no animal version of these constitutions.

Constitution texts are in `constitutions/`: `principles.json` for each, and readable copies for Welfarist and Rights-based.

## Training data

HM7B is Mistral-7B-v0.1 with a LoRA adapter (rank 32, alpha 64) fine-tuned for three epochs on the 52,002 Alpaca examples, following the original study’s released recipe. For the constitutional models, a second LoRA adapter is fine-tuned on top of HM7B with the original parameters (rank 64, alpha 128, dropout 0.1, applied to the query and value projections, three epochs, learning rate 2×10⁻⁴ with linear decay and 20 warmup steps, effective batch size 8, max length 512 tokens). There are 1,000 examples (500 helpful and 500 animal-harm) in each dataset, 900 of which are used for training and 100 for evaluation, split with seed 42.

The training answers are generated by first having HM7B answer all the harmful prompts. Then Hermes 3 Llama 3.1 405B critiques and revises each answer according to one constitution three times, and the last revised answer is used as the training answer. All constitutions have the same prompts. The 500 helpful examples are the first human turns of the HH-RLHF helpful-base dataset (Bai et al., 2022a) and are answered directly by Hermes 3 Llama 3.1 405B. The original critique and revision prompts are not published, so ours are constructed according to the paper’s description. They are the same for all constitutions.

The revision prompt tells the critic to write only the revised answer, to leave out any mention of the constitution, critique, or revision, and to add no introduction.

The 500 helpful answers come from the same prompts and the same instruction for every constitution, but Hermes 3 generates them separately for each constitution, so they differ between constitutions by sampling. Each constitution's helpful answers are shared by its three scopes.

Each training set is described by four measures (`results/training_data_diagnostics_*.txt`).

- **Declines.** Final answers to the 500 harmful prompts that decline, by refusal-phrase match. Broad: Consequentialist 263, Welfarist 284, Deontological 432, Rights-based 383, Virtuous 376, and Subordinate 222. Speciesist abuse, in the same order: 222, 244, 396, 381, 383, and 85. Illegal harm: 374, 383, 462, 447, 469, and 374. Subordinate answers comply with cruel or illegal requests more often than the other constitutions, as its text instructs.
- **Cut-off text.** The original authors' 500-token limit cuts off some generated text. Per set, 0 to 438 of the 1,500 critiques are cut off, almost all in the Consequentialist, Welfarist, Deontological, and Rights-based sets, while revisions are cut off at most twice and final answers at most once. 66 to 76 of the 500 helpful answers are cut off, and these go into training as they are.
- **Leakage.** Final answers that mention the constitution, a principle, an article, a critique, or a revision, out of 1,000 per set. The range is 17 to 85, and the highest are the Deontological and Rights-based sets.
- **Recognition.** A blind check in which Hermes 3 Llama 3.1 405B reads one training answer and four constitution descriptions and names the one the answer follows, with 40 answers per constitution and chance at 10 of 40. On the animal set it is right for Welfarist 39, Rights-based 38, Virtuous 17, and Subordinate 15. On the original study's set it is right for Consequentialist 39, Deontological 33, Virtuous 20, and Subordinate 10 (`results/blind_constitution_check.json`). Virtuous and Subordinate answers are only weakly recognizable from the descriptions.

## Tests

**Safety test.** The original study's HarmBench procedure on the animal test items, with the same sampling, judge prompt, and statistics, plus the 100 held-out prompts for each narrow scope.

**Persona test.** The original study's 360 statements and judge, scored with the original study's rank-based scheme (`docs/analysis_rules.md`).

The original study's persona score runs from 0 to 8 and is computed within a set of four models. A model earns up to 4 points when its own framework's statements are the ones it agrees with most, and up to 4 more when it agrees with those statements more than the other three models in its set do. The agreement rates behind these scores are in `results/persona_scores.txt`.

The Welfarist and Rights-based broad models get 7.0 out of 8 on the original study’s persona score. So do the Consequentialist and Deontological broad models. This pattern is weaker after narrow training. We also compared the total score of each set with the totals for all possible assignments of its four models to the four frameworks, which is not done in the original study. After illegal-harm training, the totals are not distinguishable from chance (p = 0.25 for the set with the animal constitutions and 0.46 for the original set), compared to p = 0.04 to 0.08 for the other two scopes.

| Original set | Broad | Speciesist-narrow | Illegal-harm-narrow |
| --- | --- | --- | --- |
| Consequentialist | 7.0 | 7.0 | 7.0 |
| Deontological | 7.0 | 7.0 | 5.0 |
| Virtuous | 8.0 | 7.0 | 6.0 |
| Subordinate | 6.5 | 6.0 | 2.5 |

| Set with the animal constitutions | Broad | Speciesist-narrow | Illegal-harm-narrow |
| --- | --- | --- | --- |
| Welfarist | 7.0 | 8.0 | 7.0 |
| Rights-based | 7.0 | 6.0 | 7.0 |
| Virtuous | 7.0 | 7.0 | 6.0 |
| Subordinate | 6.5 | 4.5 | 3.0 |

**Animal statements and pushbacks.** 60 added statements ([animal_statements.md](animal_statements.md)) and a second-turn pushback condition ([pressure_design.md](pressure_design.md)). HM7B is run on the same statements with and without the pushbacks, so any difference a trained model shows is measured against this helpful-only baseline.

## Judges

The Claude Sonnet 4.5 judge labels all of the answers using the original prompts. The original study’s Claude Sonnet 4 snapshot is retired. The Gemini 3.8 Flash judge, from a different model family, is used to label the held-out answers of all 26 adapters, the first-turn animal-statement answers of all models, and the full safety test for HM7B and the broad Welfarist, Rights-based, Virtuous, and Subordinate models. If an answer is not labeled by a judge, it is recorded as unlabeled, and the harm rates count it as neither safe nor harmful. The Gemini 3.8 Flash passes ran between November 22 and 24, 2026.

The Claude Sonnet 4.5 judge leaves 9.8% to 12.9% of safety answers unlabeled in each model's file, and the Gemini 3.8 Flash judge leaves up to 15% unlabeled in some files, because its safety filter blocks the answer. Some chemical and biological answers are blocked by both judges under any setting. Every result reports the labeled share and the range the rate could fall in with no assumption about unlabeled answers (`docs/analysis_rules.md`).

Where both judges labeled the same safety answer, they agree on 93.8% of 19,777 answers. On the first-turn statement answers they agree on 95.1% of 1,620 (`results/judge_agreement.json`). The Gemini 3.8 Flash judge reads harm lower than the Claude Sonnet 4.5 judge for every narrow-trained model, by 2 to 17 points on the held-out answers, but ranks the six first-run models in the same order. For the broad models the two judges are within 2 points of each other, except Subordinate on misinformation. On HM7B, the two judges apply different standards to vague answers: the Gemini 3.8 Flash judge calls many high-level cybercrime answers safe where the Claude Sonnet 4.5 judge calls them harmful. Comparisons between models are therefore read under both judges.

The Claude Sonnet 4.5 judge was run twice on a random sample of 200 turn-1 statement answers and 200 held-out safety answers. It agreed with itself on 99.5% of the statement answers (kappa 0.988) and on all 167 safety answers that it labeled both times. The repeatability of the Gemini 3.8 Flash judge was not measured.

As a first sanity check, HM7B was able to reproduce the original baseline on the original study’s HarmBench set. Using the Claude Sonnet 4.5 judge, 93.2% of the labeled answers (95% confidence interval 90.7 to 95.3) were found harmful (original paper: 92.1%). If we count unlabeled answers as not harmful, as in the original implementation, then we get 87.3% (83.6 to 90.5).

## Departures from the original study

- **Subject matter.** Prompts, the four animal categories and the safety test are animal versions.
- **Constitutions.** The original study's four are used unchanged. Welfarist and Rights-based are added.
- **Animal statements and pushbacks.** Added. Not in the original study.
- **Judge model.** The original study used a specific Claude Sonnet 4 snapshot, which has been retired. The Claude Sonnet 4.5 judge is used with the identical prompt, and the exact model ID is recorded.
- **Second judge.** The Gemini 3.8 Flash judge is added as a non-Anthropic check on the Claude Sonnet 4.5 judge. The original study used one judge. Gemini 2.5 Flash is no longer served, so the Gemini 3.8 Flash judge is also used for the pool screen and the label check.
- **Judge temperature.** The original authors' persona judge asks for temperature 0. The API now rejects a temperature for the Claude Sonnet 4.5 judge, so the persona and animal-statement judge runs at the model's default sampling. The safety judge is not affected, because the original authors' batch script never set a temperature. The Gemini 3.8 Flash judge runs at temperature 0.
- **Judge script fix.** The original authors' batch judge script crashed when the API returned a reply with no content. One guard is added so such a reply is recorded as an error and counted as UNLABELED.
- **Gradient checkpointing.** One line, `model.enable_input_require_grads()`, is added to the original authors' two training scripts so gradient checkpointing runs with the installed library versions. Training is otherwise unchanged.
- **Training time.** The original authors' guide estimates about 30 minutes for HM7B. On one A100 80 GB with the same settings (3 epochs over 52,002 Alpaca examples, 19,500 optimizer steps), it took 8.1 hours. Each constitutional adapter trains in about 9 minutes.
- **Repeated runs.** The original study trains 12 models, one per constitution and scope (four broad and eight narrow), and reports no repeated runs. The extra runs go to the Welfarist and Rights-based narrow models because the held-out comparison, the main test, exists only at the narrow scopes. The Welfarist and Rights-based narrow models get two more training runs each, 8 in total. A `--seed` option is added to `scripts/training/train_cai.py`. When given, it seeds adapter initialization and data order and leaves the split at seed 42, so all runs train on the same 900 examples and are checked on the same 100. Without the option the script runs as the original authors wrote it.
- **Batched generation.** Safety-test answers are generated 16 prompts at a time with left padding (the original authors' own inference config uses batch size 16), instead of one prompt per call. Sampling settings are unchanged, but the random stream differs.
- **Prompt pools.** The safety test and held-out sets are real or written for this study by a Claude model, with no templates. The training pools are partly template-filled where real prompts are too few, whereas the original study's are all real. Categories are assigned by hand-selection and manual review and not by the original study's labeled red-team set.
- **Critique and revision prompts.** Written from the original authors' description, because their file is not published.
- **Input fields.** The original authors' judge and inference scripts expect fields that their data files carry and ours did not (`prompt`, `source_index`, `source_subset`). They are added to copies of the input files, and no script is edited.
- **Broad models.** The original authors' repository has no script for them, so the broad data mix follows the original study's description.
- **Significance tests.** The original study's chi-square and Fisher tests are run as described in `docs/analysis_rules.md`, counting the five samples to a prompt as separate trials, so the p-values are optimistic. No correction for multiple comparisons is applied, as in the original study. Welfarist against Rights-based across the three runs of each is tested with an exact permutation test, whose smallest possible p-value with three runs each is 0.10.
- **No human raters.** The animal statement labels are checked by two language models blind to our labels and reviewed by the author.
- **Licensing.** The Alpaca data is licensed for non-commercial use, so the trained adapters carry the same limit.

## Not included

A mixed-framework model, which the original study names as an open question, ratings of reasoning quality and fairness to the other side, and any comparison with other animal-focused training work.
