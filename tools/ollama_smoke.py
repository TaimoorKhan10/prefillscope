"""Generate an untrained single-layer Llama GGUF fixture for the Ollama smoke test.

Run with Python 3.10+ in an empty directory. No pretrained assets or network.
This model tests ingestion and streaming only. Its output is meaningless.
"""

from pathlib import Path
from random import Random
from struct import pack


def string(text):
    raw = text.encode("utf-8")
    return pack("<Q", len(raw)) + raw


def array(kind, values):
    return pack("<IQ", kind, len(values)) + b"".join(values)


def generate():
    # GGUF v3 metadata types: UINT32=4, INT32=5, FLOAT32=6, STRING=8, ARRAY=9.
    rng = Random(17)
    width = 64
    vocab = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    vocab += ["▁"] + [chr(i) for i in range(33, 127)]
    types = [2, 3, 3] + [6] * 256 + [1] * (len(vocab) - 259)
    info = {
        "general.architecture": (8, string("llama")),
        "general.name": (8, string("PrefillScope stream fixture")),
        "llama.attention.layer_norm_rms_epsilon": (6, pack("<f", 1e-5)),
        "tokenizer.ggml.model": (8, string("llama")),
        "tokenizer.ggml.tokens": (9, array(8, [string(s) for s in vocab])),
        "tokenizer.ggml.token_type": (9, array(5, [pack("<i", t) for t in types])),
        "tokenizer.ggml.scores": (9, array(6, [pack("<f", -1)] * len(vocab))),
    }
    for key, value in {
        "general.file_type": 0,  # F32
        "llama.context_length": 2048,
        "llama.embedding_length": width,
        "llama.block_count": 1,
        "llama.attention.head_count": 2,
        "llama.attention.head_count_kv": 2,
        "llama.rope.dimension_count": 32,
        "llama.feed_forward_length": 128,
        "llama.vocab_size": len(vocab),
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.unknown_token_id": 0,
    }.items():
        info[key] = (4, pack("<I", value))

    tensors = bytearray()
    data = bytearray()

    def add(name, shape, values):
        # GGUF dimensions start with the contiguous dimension. Type 0 is F32.
        tensors.extend(string(name + ".weight") + pack("<I", len(shape)))
        tensors.extend(pack(f"<{len(shape)}QIQ", *shape, 0, len(data)))
        data.extend(pack(f"<{len(values)}f", *values))
        data.extend(bytes(-len(data) % 32))

    def random_weights(size):
        return [rng.uniform(-0.1, 0.1) for _ in range(size)]

    add("token_embd", (width, len(vocab)), random_weights(width * len(vocab)))
    for name in ("blk.0.attn_norm", "blk.0.ffn_norm", "output_norm"):
        add(name, (width,), [1.] * width)
    for label in ("q", "k", "v", "output"):
        add("blk.0.attn_" + label, (width, width), random_weights(width * width))
    for label in ("gate", "up", "down"):
        shape = (128, width) if label == "down" else (width, 128)
        add("blk.0.ffn_" + label, shape, random_weights(width * 128))

    # Greedy decoding chooses printable ASCII. Opposite rows ensure a positive
    # logit for a nonzero first coordinate, avoiding EOS and incomplete UTF-8 bytes.
    head = [0.] * (width * len(vocab))
    head[width * vocab.index("a")] = 1.0
    head[width * vocab.index("b")] = -1.0
    add("output", (width, len(vocab)), head)

    header = pack("<4sIQQ", b"GGUF", 3, 12, len(info))
    metadata = b"".join(string(k) + pack("<I", kind) + v for k, (kind, v) in info.items())
    prefix = header + metadata + tensors
    return prefix + bytes(-len(prefix) % 32) + data


if __name__ == "__main__":
    with Path("tiny.gguf").open("xb") as output:
        output.write(generate())
    with Path("Modelfile").open("x", encoding="utf-8") as spec:
        spec.write('FROM ./tiny.gguf\nTEMPLATE """{{ .Prompt }}"""\n'
                   'PARAMETER temperature 0\nPARAMETER num_ctx 2048\n')
