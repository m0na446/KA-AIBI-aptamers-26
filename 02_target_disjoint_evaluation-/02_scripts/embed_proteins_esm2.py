#!/usr/bin/env python3
"""
Step 1 of 2: embed every protein in the dataset with ESM-2, cache to disk.

Why: AptaTrans encodes proteins with a 6-layer transformer over a 715-token
vocabulary of 3-mers, pretrained on a small PDB-derived corpus. It has no
meaningful representation of a protein it has not seen, which is a mechanical
explanation for the collapse under target-disjoint evaluation.

ESM-2 was pretrained on ~65M UniRef sequences. Proteins with similar folds or
families land near each other in its embedding space whether or not they appear
in our data, so a model built on these embeddings has a route to generalise
that AptaTrans structurally lacks.

Run this ONCE. The checkpoint download needs internet, so run it on the login
node, not inside a job.

    module load machine_learning/2025.01
    pip install --user fair-esm
    python embed_proteins_esm2.py

Writes protein_embeddings_esm2.npz (~350 proteins x 1280 floats, a few MB).
"""

import argparse
import pickle
import sys
import time

import numpy as np
import torch


def load_proteins(paths):
    """Collect every unique protein sequence across the given dataset files."""
    seqs = set()
    for p in paths:
        try:
            with open(p, "rb") as fr:
                d = pickle.load(fr)
            n = d["protein"].nunique()
            seqs |= set(d["protein"])
            print(f"  {p:40s} {n:5d} unique proteins")
        except FileNotFoundError:
            print(f"  {p:40s} not found, skipped")
    return sorted(seqs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[
        "data/dataset_split.pickle",
        "data/dataset_split_negfix.pickle",   # picked up once Abeer delivers
        "data/dataset_li_grouped.pickle",
    ])
    ap.add_argument("--out", default="protein_embeddings_esm2.npz")
    ap.add_argument("--model", default="esm2_t33_650M_UR50D",
                    help="esm2_t33_650M_UR50D (1280-dim) or "
                         "esm2_t12_35M_UR50D (480-dim, much faster)")
    ap.add_argument("--max-len", type=int, default=1022,
                    help="ESM-2's positional limit. Longer proteins are "
                         "truncated; attention is quadratic, so this also "
                         "bounds memory.")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    try:
        import esm
    except ImportError:
        sys.exit("fair-esm not installed. Run: pip install --user fair-esm")

    print("collecting proteins:")
    proteins = load_proteins(args.data)
    print(f"\n{len(proteins)} unique sequences total")

    lens = np.array([len(s) for s in proteins])
    over = (lens > args.max_len).sum()
    print(f"length: min {lens.min()}, median {int(np.median(lens))}, max {lens.max()}")
    print(f"exceeding {args.max_len} and truncated: {over} "
          f"({over/len(proteins)*100:.1f}%)")
    if over:
        print("  NOTE: truncation keeps the N-terminal region. For proteins where")
        print("  the binding site sits C-terminal this loses relevant signal, and")
        print("  is a limitation worth stating.")

    print(f"\nloading {args.model}")
    print("(first run downloads the checkpoint - needs internet, login node only)")
    model, alphabet = getattr(esm.pretrained, args.model)()
    batch_converter = alphabet.get_batch_converter()
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    n_layers = model.num_layers
    print(f"device: {device}, layers: {n_layers}")
    if device == "cpu":
        print("WARNING: no GPU. This will be slow but is survivable at this scale.")

    embeddings = []
    t0 = time.time()

    for i in range(0, len(proteins), args.batch_size):
        batch = proteins[i:i + args.batch_size]
        # truncate here rather than letting ESM error out
        data = [(f"p{i+j}", s[:args.max_len]) for j, s in enumerate(batch)]

        _, _, tokens = batch_converter(data)
        tokens = tokens.to(device)

        with torch.no_grad():
            out = model(tokens, repr_layers=[n_layers])
        reps = out["representations"][n_layers]

        # mean-pool over residues, excluding BOS/EOS and padding
        for j, (_, seq) in enumerate(data):
            L = len(seq)
            emb = reps[j, 1:L + 1].mean(0)          # skip BOS at index 0
            embeddings.append(emb.cpu().numpy())

        done = i + len(batch)
        if done % 40 == 0 or done == len(proteins):
            el = time.time() - t0
            print(f"  [{done}/{len(proteins)}] {el:.0f}s elapsed, "
                  f"{el/done*len(proteins):.0f}s projected")

    E = np.vstack(embeddings).astype(np.float32)
    print(f"\nembeddings: {E.shape}")

    np.savez_compressed(args.out, sequences=np.array(proteins, dtype=object),
                        embeddings=E, model=args.model)
    print(f"wrote {args.out}")

    # quick sanity check: nearest neighbours should be biologically sensible
    print("\nsanity check - nearest neighbours by cosine similarity:")
    norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    sim = norm @ norm.T
    np.fill_diagonal(sim, -1)
    for idx in [0, len(proteins) // 2, len(proteins) - 1]:
        nn = sim[idx].argmax()
        print(f"  protein {idx} (len {len(proteins[idx])}) -> "
              f"nearest is {nn} (len {len(proteins[nn])}), "
              f"cos {sim[idx, nn]:.3f}")
    print("  Identical or near-identical lengths with high similarity usually")
    print("  means related proteins, which is what we want to see.")


if __name__ == "__main__":
    main()
