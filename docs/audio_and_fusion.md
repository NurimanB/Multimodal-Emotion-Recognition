# Audio branch and fusion plan

## Stage A: audio-only baseline (this branch)

- Data: MELD raw clips (official `MELD.Raw.tar.gz`), audio track only, 16 kHz mono. Same train/dev/test split and the same 7 labels as the text branch; rows are matched by Dialogue_ID / Utterance_ID.
- Encoders (frozen): WavLM-large, HuBERT-large, XLS-R 300M. Each hidden layer is mean-pooled over time; clips longer than 15 s are cut.
- Head: softmax weights over layers -> LayerNorm -> Linear(1024, 256) -> GELU -> Linear(256, 7), dropout 0.3, AdamW, cosine schedule, square-root inverse-frequency class weights, best epoch on dev weighted F1.
- Expected range: published frozen-encoder results on MELD audio are about 0.45-0.49 weighted F1 (e.g. 0.493 test with XLS-R 2B layer 26, arXiv 2509.05634). Text alone is ~0.64-0.67, so audio is judged by how much it adds in fusion, not alone.
- Things to report: per-layer weights (which layers carry emotion), per-class F1 (audio usually helps anger/surprise and hurts disgust/fear), English vs multilingual encoder.

## Stage B: late fusion (scripts/fusion_eval.py, no extra training)

`log p = (1 - w) log p_text + w log p_audio`, with `w` and a neutral bias tuned on dev. This gives the first multimodal number and a lower bound for every learned fusion. If `w` comes out near 0 the audio features are too weak and Stage C is not worth it until Stage A improves.

## Stage C: learned fusion (next)

1. Feature-level fusion: concatenate the text model's pooled [CLS] vector (from the best fine-tuned text checkpoint) with the mixed audio vector, train a small gated MLP on MELD train. Cheap, both encoders frozen.
2. Text-led cross-modal attention: text tokens are the queries, audio frames (last layers of WavLM, kept per frame, not pooled) are keys/values; residual gate so the model can fall back to text. Text encoder fine-tuned with a low LR, audio encoder frozen or top layers unfrozen.
3. Dialogue context stays on the text side (previous turns, `n_context`), the audio of the target utterance only.
4. Distillation for Kazakh/Russian: the fused MELD model is the teacher; on KK/RU audio without enough labels, the student is trained on our real hand-labelled clips plus the teacher's soft labels on the text transcript (needs the supervisor's OK, see the pseudo-label question).

Video (faces) joins Stage C the same way as audio once the audio fusion works.

## Stage D: fine-tuning the audio encoder (if Stage A is below ~0.45)

Unfreeze the top 4-6 WavLM layers with LR 1e-5 and train end to end on MELD audio (needs a bigger GPU than a T4 for 15 s clips; batch by length).
