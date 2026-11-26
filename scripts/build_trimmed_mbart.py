"""Build GFSLT-style trimmed mBART and mytran from all text."""
from __future__ import annotations

import argparse
import json
import sys
import shutil
from pathlib import Path

from transformers import MBartConfig, MBartForConditionalGeneration, MBartTokenizer
from hftrim.TokenizerTrimmer import TokenizerTrimmer
from hftrim.ModelTrimmers import MBartTrimmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_norm import row_text


def load_texts(manifests):
    texts = []
    for manifest in manifests:
        with open(manifest, encoding='utf-8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                try:
                    text = row_text(row).strip()
                except ValueError:
                    continue
                if text:
                    texts.append(text)
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mbart', default=str(ROOT / 'models/mbart-large-cc25'))
    parser.add_argument('--manifest', action='append', default=[])
    parser.add_argument('--trimmed-out', default=str(ROOT / 'models/MBart_trimmed_all'))
    parser.add_argument('--mytran-out', default=str(ROOT / 'models/mytran_all'))
    parser.add_argument('--encoder-layers', type=int, default=3)
    parser.add_argument('--decoder-layers', type=int, default=3)
    args = parser.parse_args()
    manifests = args.manifest or [str(ROOT / 'manifest_sign.jsonl'), str(ROOT / 'clip_manifest_all_gloss_10000_sentence.jsonl')]
    texts = load_texts(manifests)
    print(f'texts={len(texts)}')

    tokenizer = MBartTokenizer.from_pretrained(args.mbart, src_lang='zh_CN', tgt_lang='zh_CN', local_files_only=True)
    # hf-trim 3.0.1 expects this old tokenizer attribute. Newer transformers
    # exposes language codes differently, so patch it for compatibility.
    if not hasattr(tokenizer, 'additional_special_tokens'):
        tokenizer.additional_special_tokens = list(getattr(tokenizer, 'lang_code_to_id', {}).keys())
    model = MBartForConditionalGeneration.from_pretrained(args.mbart, local_files_only=True)

    tt = TokenizerTrimmer(tokenizer)
    tt.make_vocab(texts)
    # hf-trim expects a *.model sentencepiece file. mBART saves
    # sentencepiece.bpe.model, so make a compatible copy before trimming.
    tmp_tok = Path(tt.save_tokenizer())
    src_spm = None
    for name in ('sentencepiece.bpe.model', 'sentence.bpe.model', 'spiece.model'):
        candidate = Path(args.mbart) / name
        if candidate.exists():
            src_spm = candidate
            break
    if src_spm is None:
        raise FileNotFoundError(f'No SentencePiece model found under {args.mbart}')
    shutil.copyfile(src_spm, tmp_tok / 'spiece.model')
    tt.load_spm(str(tmp_tok))
    tt.trim_spm()
    tt.save_spm(str(tmp_tok))
    tt.trim_tokenizer(str(tmp_tok))
    tt.cleanup()
    mt = MBartTrimmer(model, model.config, tt.trimmed_tokenizer)
    mt.make_weights(tt.trimmed_vocab_ids)
    mt.make_model()

    trimmed_out = Path(args.trimmed_out)
    trimmed_out.mkdir(parents=True, exist_ok=True)
    tt.trimmed_tokenizer.save_pretrained(trimmed_out)
    mt.trimmed_model.save_pretrained(trimmed_out)

    config = MBartConfig.from_pretrained(args.mbart, local_files_only=True)
    config.vocab_size = mt.trimmed_model.config.vocab_size
    config.encoder_layers = args.encoder_layers
    config.decoder_layers = args.decoder_layers
    config.num_hidden_layers = args.encoder_layers
    mytran = MBartForConditionalGeneration._from_config(config=config)
    mytran.model.shared = mt.trimmed_model.model.shared
    # initialize lm_head from trimmed embedding too, so logits are in the same small vocab space
    if mytran.lm_head.weight.shape == mt.trimmed_model.model.shared.weight.shape:
        mytran.lm_head.weight = mytran.model.shared.weight
    mytran_out = Path(args.mytran_out)
    mytran_out.mkdir(parents=True, exist_ok=True)
    mytran.save_pretrained(mytran_out)
    tt.trimmed_tokenizer.save_pretrained(mytran_out)

    meta = {'manifests': manifests, 'texts': len(texts), 'vocab_size': mt.trimmed_model.config.vocab_size}
    (trimmed_out / 'trim_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    (mytran_out / 'trim_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'trimmed={trimmed_out} mytran={mytran_out} vocab={mt.trimmed_model.config.vocab_size}')


if __name__ == '__main__':
    main()
