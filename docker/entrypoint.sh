#!/usr/bin/env bash
# One entrypoint for the whole pipeline: mer <command> [args]
set -euo pipefail

DATA="${MER_DATA_DIR:-/data}"
OUT="${MER_OUT_DIR:-/outputs}"

usage() {
cat <<TXT
Usage: mer <command> [args]

  gpu                              show the GPU that the container sees
  prep                             download MELD into \$MER_DATA_DIR/meld
  kk [args]                        Kazakh labels: \$MER_DATA_DIR/own/kk_labeling_pool_3000.xlsx
                                   -> \$MER_DATA_DIR/own/kk_labeled.csv (+ report)
  data [key=value ...]             build the pooled EN/RU/KK text set (configs/data_text_v2.yaml)
                                   into \$MER_DATA_DIR/text_v2; adds Kazakh labels if kk_labeled.csv exists
  pooled <config> [key=value ...]  train on the pooled set, e.g. mer pooled text_xlmr_large_pooled_balanced
  train <config> [key=value ...]   MELD encoder run, e.g. mer train text_xlmr_large seed=1 n_future=1
  qwen  <config> [key=value ...]   Qwen QLoRA run (mer.text.train_llm), e.g. mer qwen text_qwen7b_qlora
  ensemble <run> [<run> ...]       average the saved probabilities of runs in \$MER_OUT_DIR
  audio-prep [args]                download the raw MELD clips (~10 GB) and keep 16 kHz audio
                                   in \$MER_DATA_DIR/meld_audio (~1.3 GB)
  audio <config> [key=value ...]   audio run (mer.audio.train), e.g. mer audio audio_wavlm_large seed=1
  fusion <text runs> -- <audio runs>  late fusion of text and audio runs in \$MER_OUT_DIR
  all                              prep + kk + data + smoke_pooled + pooled main run
  shell                            open a bash shell

<config> is a path or a name from configs/ (text_xlmr_large = configs/text_xlmr_large.yaml).
Results go to \$MER_OUT_DIR/<run>/, checkpoints to \$MER_OUT_DIR/checkpoints/<run>/. The run name is the
config name; set RUN=<name> (docker run -e RUN=...) to change it, e.g. one name per seed.
A later key=value wins, so any setting can still be overridden by hand.
TXT
}

config_path() {
    local cfg="${1:?config is missing}"
    [ -f "$cfg" ] || cfg="configs/${cfg%.yaml}.yaml"
    echo "$cfg"
}

run_training() {  # run_training <module> <config> [overrides...]
    local module="$1" cfg
    cfg="$(config_path "${2:-}")"
    shift 2
    local name="${RUN:-$(basename "$cfg" .yaml)}"
    python -m "$module" --config "$cfg" \
        data_dir="$DATA/meld" pooled_dir="$DATA/text_v2" \
        output_dir="$OUT/$name" checkpoint_dir="$OUT/checkpoints/$name" "$@"
}

run_llm() {  # train_llm has no pooled_dir option
    local cfg
    cfg="$(config_path "${1:-}")"
    shift
    local name="${RUN:-$(basename "$cfg" .yaml)}"
    python -m mer.text.train_llm --config "$cfg" \
        data_dir="$DATA/meld" output_dir="$OUT/$name" checkpoint_dir="$OUT/checkpoints/$name" "$@"
}

run_audio() {  # features are cached per encoder in $DATA/meld_audio/features/<config name>
    local cfg
    cfg="$(config_path "${1:-}")"
    shift
    local name="${RUN:-$(basename "$cfg" .yaml)}"
    python -m mer.audio.train --config "$cfg" \
        data_dir="$DATA/meld" audio_dir="$DATA/meld_audio" \
        features_dir="$DATA/meld_audio/features/$(basename "$cfg" .yaml | sed s/^audio_//)" output_dir="$OUT/$name" "$@"
}

kk_labels() {
    local sheet="$DATA/own/kk_labeling_pool_3000.xlsx"
    if [ ! -f "$sheet" ]; then
        echo "no Kazakh workbook at $sheet, skipping"
        return 0
    fi
    local meta=()
    [ -f "$DATA/own/kk_labeling_pool_meta.csv" ] && meta=(--meta "$DATA/own/kk_labeling_pool_meta.csv")
    python -m mer.data.kk_from_sheet --sheet "$sheet" --out "$DATA/own/kk_labeled.csv" "${meta[@]}" "$@"
}

build_data() {
    local args=(--config configs/data_text_v2.yaml cache_dir="$DATA/raw" out_dir="$DATA/text_v2")
    if [ -f "$DATA/own/kk_labeled.csv" ]; then
        args+=(kk_csv="$DATA/own/kk_labeled.csv")
    else
        echo "no $DATA/own/kk_labeled.csv: building EN + RU only"
        args+=("sources=[meld,emorynlp,dailydialog,goemotions,brighter_eng,semeval18_ec,isear,xed_en,empathetic,carer,cedr,brighter_rus,xed_ru]")
    fi
    python -m mer.data.build_text "${args[@]}" "$@"
}

cmd="${1:-help}"
[ $# -gt 0 ] && shift

case "$cmd" in
    gpu)
        nvidia-smi || echo "nvidia-smi not found: start the container with --gpus all"
        python -c "import torch; print('cuda available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
        ;;
    prep)     python scripts/download_meld.py --data_dir "$DATA/meld" "$@" ;;
    kk)       kk_labels "$@" ;;
    data)     build_data "$@" ;;
    pooled)   run_training mer.text.train "$@" dataset=pooled ;;
    train)    run_training mer.text.train "$@" ;;
    qwen)     run_llm "$@" ;;
    ensemble)
        runs=()
        for r in "$@"; do runs+=("$OUT/$r"); done
        python scripts/ensemble_eval.py "${runs[@]}"
        ;;
    audio-prep)
        python scripts/download_meld.py --data_dir "$DATA/meld"
        python -m mer.data.meld_audio --audio_dir "$DATA/meld_audio" --work_dir "$DATA/meld_raw" "$@"
        ;;
    audio)    run_audio "$@" ;;
    fusion)
        text=() audio=() side=text
        for r in "$@"; do
            if [ "$r" = "--" ]; then side=audio; continue; fi
            if [ $side = text ]; then text+=("$OUT/$r"); else audio+=("$OUT/$r"); fi
        done
        python scripts/fusion_eval.py --text "${text[@]}" --audio "${audio[@]}"
        ;;
    all)
        python scripts/download_meld.py --data_dir "$DATA/meld"
        kk_labels
        [ -f "$DATA/text_v2/train_full.parquet" ] || build_data
        RUN=smoke_pooled run_training mer.text.train smoke_pooled dataset=pooled
        run_training mer.text.train text_xlmr_large_pooled_balanced dataset=pooled
        ;;
    shell)    exec bash ;;
    help|-h|--help) usage ;;
    *)        echo "unknown command: $cmd" >&2; usage >&2; exit 2 ;;
esac
