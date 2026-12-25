#!/usr/bin/env python3
"""Reference embeddings for validating TueriLLM's Mistral Embed forward pass.

Loads the real model (HF transformers, trust_remote_code) and runs its text tower on
raw token-id sequences — the same ids fed to `embed_run` — so the comparison isolates the
forward pass from tokenizer plumbing. Runs on CPU by default (small, no CUDA/torch match
needed); a few short sequences take seconds.

Usage:
    python embed_reference.py <model_dir> < ids.json > ref_embeddings.json
    # ids.json: [[int,...], ...]   output: [[float,...], ...]

Then compare cosine similarity between this output and embed_run's, per sequence; a
correct forward pass gives ~1.0.
"""
import json
import sys

import torch
from transformers import AutoModel


def main() -> None:
    model_dir = sys.argv[1]
    seqs = json.load(sys.stdin)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32)
    model.eval()

    out = []
    with torch.no_grad():
        for ids in seqs:
            input_ids = torch.tensor([ids], dtype=torch.long)
            emb = model.get_text_features(input_ids=input_ids, normalize=True)
            out.append(emb[0].float().tolist())
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
