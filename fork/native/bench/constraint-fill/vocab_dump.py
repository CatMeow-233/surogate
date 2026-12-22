"""Writes a Hugging Face tokenizer.json vocabulary as the byte strings the serve engine hands its grammar compilers.

The engine (csrc/src/serve/family/impl/frontend/frontend.cpp, Frontend::compile_json_constraint) builds the grammar
vocabulary as one byte string per token id up to the model's token domain: the token's decoded bytes, or an empty
string for special and unused ids. This script does the same for a byte-level BPE tokenizer.json (Qwen, Llama 3)
so that bench.cpp can compile grammars over a real vocabulary without the engine.

usage: python3 -I vocab_dump.py TOKENIZER_JSON OUT_FILE DOMAIN STOP_ID [STOP_ID ...]

Output: b"SVOC", uint32 domain, uint32 stop count, the stop ids (uint32), then per id uint32 length and the bytes.
"""

import json
import struct
import sys


def byte_decoder():
    """Inverse of the GPT-2 bytes_to_unicode table used by byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main() -> None:
    path, out, domain = sys.argv[1], sys.argv[2], int(sys.argv[3])
    stops = [int(s) for s in sys.argv[4:]]
    data = json.load(open(path, encoding="utf-8"))
    model = data["model"]
    if model.get("type") != "BPE":
        sys.exit(f"{path}: model type {model.get('type')!r}, only byte-level BPE is supported")
    decode = byte_decoder()
    vocab = [b""] * domain
    for token, idx in model["vocab"].items():
        if idx < domain:
            vocab[idx] = bytes(decode[c] for c in token)
    for added in data.get("added_tokens", []):
        if added["id"] < domain:
            vocab[added["id"]] = b"" if added.get("special", False) else added["content"].encode("utf-8")
    with open(out, "wb") as f:
        f.write(b"SVOC" + struct.pack("<II", domain, len(stops)))
        f.write(struct.pack(f"<{len(stops)}I", *stops))
        for token in vocab:
            f.write(struct.pack("<I", len(token)) + token)
    print(f"{out}: {domain} ids, {sum(1 for t in vocab if t)} non-empty, stops {stops}")


if __name__ == "__main__":
    main()
