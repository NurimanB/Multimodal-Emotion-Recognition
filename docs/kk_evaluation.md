# Kazakh evaluation

`python -m mer.evaluation.kk_eval` scores trained text models on our Kazakh texts and puts the
result next to the same model's English and Russian scores. The main question is zero-shot
transfer: how good is a model on Kazakh when it was trained only on English (MELD) or on
English + Russian (pooled set without `kk_annotated`)?

## Kazakh data

| file | what | label | group (for split and bootstrap) |
|---|---|---|---|
| `kk_form_labeled.csv` | Google Form texts (`form_to_dataset.py`), ids `kf_<respondent>_<n>` | the writer's own choice | respondent |
| `kk_labeled.csv` | hand-labelled reviews (`mer.data.kk_from_sheet`), ids `kz…` | two annotators | row |

Both have the columns `id, text, emotion`. Form texts are elicited (people wrote them for a given
situation), reviews are natural, so the table shows both together and each one separately.

One respondent writes up to 7 texts in the same style, so texts are not independent:

- 95% intervals are a **cluster bootstrap**: whole respondents are resampled (`--n_boot`, default 1000);
- the train/dev/test split is a hash of the respondent (form) or of the row id (reviews), the same
  rule as `form_to_dataset.py` and `kk_from_sheet`, so a respondent is never in two splits;
- `--write_folds k` writes `kk_folds.csv`: k folds with every respondent in one fold, for later
  few-shot runs on Kazakh.

If a model was trained on the pooled set **with** Kazakh rows, every Kazakh text it saw is removed
from the evaluation of all models (so they are compared on the same rows), and its row in the table
says `saw KK in training = True`. Run configs that cannot be checked give `None`.

## Models to compare

kk_eval needs the checkpoint, so train with `save_model=true` (about 2 GB per XLM-R-large run):

```bash
# 1. English only (MELD), the best MELD recipe
python -m mer.text.train --config configs/text_xlmr_large.yaml save_model=true \
    n_future=1 class_weight_power=0.5 focal_gamma=2 seed=1 \
    output_dir=outputs/xlmr_meld_s1 checkpoint_dir=checkpoints/xlmr_meld_s1
# 2. English + Russian, no Kazakh (zero-shot for Kazakh)
python -m mer.text.train --config configs/text_xlmr_large_pooled_nokk.yaml
# 3. (optional) the same pooled run with Kazakh rows, to see what the Kazakh labels add
python -m mer.text.train --config configs/text_xlmr_large_pooled_balanced.yaml save_model=true
```

## Run

```bash
python -m mer.evaluation.kk_eval \
    --kk data/own/kk_form_labeled.csv data/own/kk_labeled.csv \
    --model xlmr_meld=outputs/xlmr_meld_s1 \
    --model xlmr_pooled_nokk=outputs/text_xlmr_large_pooled_nokk \
    --model xlmr_pooled=outputs/text_xlmr_large_pooled_balanced \
    --pooled_dir data/text_v2 --out outputs/kk_eval
```

In Docker: `mer kkeval --model xlmr_meld=/outputs/xlmr_meld_s1 --model ...` (the Kazakh files in
`/data/own/` and `--pooled_dir /data/text_v2` are filled in).

Options: `--split test` (only the respondent-split test part; use it when a model was trained on
Kazakh train rows), `--kinds form` or `--kinds reviews`, `--limit_pooled N` (EN/RU rows per
language, whole dialogues), `--no_pooled`, `--refresh` (predict again). Predictions are cached in
`<out>/<model>/`, so changing the Kazakh files or options and running again only recomputes the
metrics for rows that were already predicted. Without `--model` it only writes `kk_rows.csv`
(counts and splits), which needs no GPU.

## Output

- `comparison.md`: per model EN/RU weighted F1 (pooled test, same checkpoint), Kazakh weighted F1
  with 95% CI, Kazakh macro F1, form and reviews separately, the gaps KK − EN and KK − RU, a
  majority-class floor, the paired difference of each model against the first one (same resamples),
  and Kazakh F1 per class with the support;
- `results.json`: everything above plus confusion matrices and scores per pooled source;
- `<model>/kk_confusion.png`, `<model>/kk_predictions.csv`, `<model>/pooled_predictions.csv`;
- `kk_rows.csv`: the Kazakh rows that were scored, with group and split.

Classes with fewer than 20 Kazakh examples are named under the per-class table: their F1 is noise.
The form label is the writer's choice and is not checked by a second person until
`kk_form_review.xlsx` is done; say so when reporting the form numbers.
