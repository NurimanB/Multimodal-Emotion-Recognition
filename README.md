# Multimodal emotion recognition

KBTU diploma project (6B06103 Mathematical and Computer Modeling): emotion recognition from text, audio and video, with Kazakh, Russian and English in scope. Work goes stage by stage; the first stage is text-only emotion recognition on MELD.

## Current stage: text branch on MELD

- Data: MELD text (train 9,989 / dev 1,109 / test 2,610 utterances, 7 emotions: neutral, joy, surprise, anger, sadness, disgust, fear).
- Models: RoBERTa-large and DeBERTa-v3-base with target text and previous dialogue turns; archived XLM-R-large results are also retained.
- Baseline: train-only TF-IDF with Logistic Regression.
- Metric: weighted F1 (also macro F1 and accuracy, per-class report and confusion matrix).
- Loss: class-weighted cross-entropy; the DeBERTa setup uses square-root inverse-frequency weights.

## Pooled text dataset (EN / RU / KK)

`python -m mer.data.build_text --config configs/data_text_v1.yaml` downloads the real text emotion corpora, maps every label to the 7 MELD emotions and writes `data/text_v1/{train,dev,test}.parquet` with `stats.md` (counts per source, language and class, and removed rows). On Colab use `notebooks/colab_build_text_data.ipynb`.

`configs/data_text_v2.yaml` adds more real human-labelled sources for the rare classes (SemEval-2018 E-c, ISEAR, XED, EmpatheticDialogues), our Kazakh labels (`python -m mer.data.kk_from_sheet` turns the labelling workbook into `kk_labeled.csv`) and balances train per language: each class is cut to at most `max_ratio` x the rarest class of that language (never below `min_cap`), keeping MELD, then human labels, before projected and hashtag labels. Only rows are removed, nothing is copied or generated; dev and test are unchanged and `train_full.parquet` keeps the unbalanced set. Rows with `context_only=True` are earlier dialogue turns kept as context and must not be used as training examples.

| source | lang | labels | notes |
|---|---|---|---|
| MELD | en | 7, same classes | never changed (benchmark) |
| EmoryNLP | en | 7 (feeling wheel) | Peaceful/Powerful dropped; copies of MELD lines removed |
| DailyDialog | en | 7, same classes | dialogues |
| GoEmotions | en | 27 + neutral | official Ekman grouping, single-label rows only |
| BRIGHTER (SemEval-2025 T11) | en, ru | 6 binary | no emotion = neutral, single-label only |
| CARER | en | 6 | labels from hashtags (`weak=True`), love = joy |
| SemEval-2018 E-c | en | 11 binary | love/optimism = joy, pessimism = sadness; v2 |
| ISEAR | en | 7 | situations; shame/guilt dropped; v2 |
| XED | en | Plutchik 8 + neutral | subtitles; anticipation/trust dropped; v2 |
| EmpatheticDialogues | en | 32 | the speaker's situation text; only clear emotions kept; v2 |
| CEDR | ru | 5 + no emotion | no emotion = neutral |
| XED (projected) | ru | Plutchik 8 | human Russian subtitles, labels from the aligned English line (`projected=True`); v2 |
| own Kazakh set | kk | 7 | hand-labelled, see `docs/annotation_guide_kk.md` |

Machine-translated and LLM-generated corpora are not used. IEMOCAP transcripts can be added from a local CSV (`iemocap_csv=...`) once the licence is signed.

## Kazakh evaluation

`python -m mer.evaluation.kk_eval --kk <kazakh csv files> --model NAME=<run folder> ... --pooled_dir data/text_v2` scores saved checkpoints on our Kazakh texts (Google Form and hand-labelled reviews) next to their English and Russian pooled-test scores, with respondent-level bootstrap intervals. `configs/text_xlmr_large_pooled_nokk.yaml` trains the English + Russian model for the zero-shot comparison. Details: `docs/kk_evaluation.md`.

## Layout

```
configs/            run settings (YAML), one file per experiment
notebooks/          Colab notebook: clone, install, download data, train
scripts/            data download and inspection
src/mer/data/       dataset loading (meld.py)
src/mer/text/       text model training (train.py)
tests/              unit tests (pytest)
```

Data, checkpoints and outputs are not committed (see `.gitignore`).

## Run on Colab

Open `notebooks/colab_text_meld.ipynb` in Colab (File → Open notebook → GitHub), pick a GPU runtime, and run the cells. Results are written to `MyDrive/diploma-mer/outputs/<run>/results.json`.

## Run locally

```bash
pip install -r requirements.txt
pip install -e .
python scripts/download_meld.py --data_dir data/meld
python -m mer.text.train --config configs/smoke.yaml
python -m mer.text.train --config configs/text_xlmr_large.yaml n_context=5 lr=2e-5
pytest
```

Any `key=value` after the config overrides that setting (see `DEFAULTS` in `src/mer/text/train.py`).

## Run in Docker

For a machine with an NVIDIA GPU (needs Docker and the NVIDIA container toolkit) and internet access (datasets and models are downloaded on first use).

```bash
docker build -t mer .
D="docker run --rm --gpus all -v $PWD/data:/data -v $PWD/outputs:/outputs -v $PWD/.cache:/cache mer"
$D gpu                                       # check that the GPU is visible
$D prep                                      # download MELD into ./data/meld
$D kk                                        # ./data/own/kk_labeling_pool_3000.xlsx -> kk_labeled.csv
$D data                                      # pooled EN/RU/KK text set -> ./data/text_v2
$D pooled smoke_pooled                       # a few minutes: checks the whole pooled pipeline
$D pooled text_xlmr_large_pooled_balanced    # main run: whole pool, class-balanced sampling
$D -e RUN=xlmr_s1 train text_xlmr_large seed=1 n_future=1 class_weight_power=0.5 focal_gamma=2
$D -e RUN=qwen qwen text_qwen7b_qlora        # Qwen2.5-7B QLoRA
$D ensemble xlmr_s1 qwen                     # average saved probabilities
$D kkeval --model xlmr_nokk=/outputs/text_xlmr_large_pooled_nokk   # Kazakh vs EN/RU scores
$D all                                       # prep + kk + data + pooled smoke + pooled main run
```

Results go to `./outputs/<run>/` (`results.json`: MELD dev/test scores, and for pooled runs F1 per language and source on the pooled test set); model downloads are cached in `./.cache`. Set `-e RUN=<name>` to choose the run name (default: config name). Any `key=value` after the config overrides it, the same as locally. If `./data/text_v2` was already built (e.g. on Colab), copy it there and skip `data`.

## Working together

- `main` should always run. Do new work on a branch (`text-context-window`, `audio-baseline`, ...) and merge with a pull request.
- One config file per experiment that goes into the thesis, so every number can be reproduced.
- Log every training run in the Notion Experiments table (run name, config, dev/test weighted F1).

## DeBERTa-v3-base experiments

Open [notebooks/colab_deberta_meld.ipynb](notebooks/colab_deberta_meld.ipynb)
for the TF-IDF baseline, DeBERTa training, three-seed ensemble, evaluation
and inference. The T4 preset uses batch 4, accumulation 4, 256 tokens,
FP16, gradient checkpointing and best-dev checkpoint selection.

~~~bash
python -m pip install -r requirements-experiments.txt
python -m pip install -e .
python -m mer.text.train --config configs/text_deberta_v3_base.yaml
python scripts/run_deberta_multiseed.py
~~~

The equal mean of seeds 42, 123 and 2025 reaches test weighted F1 0.658646.
Combining it with RoBERTa reaches 0.668079 (macro F1 0.511280).
The benchmark had already been inspected in earlier iterations; within-run
checkpoint and ensemble selection use dev only.

Results follow the existing layout: one JSON per run, with all runs listed in
[results/model_comparison.csv](results/model_comparison.csv).
See [results/README.md](results/README.md) for the table, figures and limitations.

Training, inference, baselines and reporting share the utilities in
src/mer/evaluation. Existing model folders on Drive are located from recorded
run metadata. Raw probabilities, trainer logs and model weights stay outside
Git; selected metrics and figures are committed.

For a local source ZIP before pushing, run python scripts/build_colab_bundle.py
and upload dist/mer_experiments_colab.zip in the notebook setup cell.
