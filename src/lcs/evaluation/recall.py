"""Needle-in-a-haystack recall benchmark: plants facts or strings in real corpus text and scores the answer to a
query at a controlled distance. Also builds the training inputs used for recall fine-tuning."""
from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

NAMES = ["Mary", "John", "Daniel", "Sandra", "Bill", "Fred", "Jeff", "James", "William", "George", "Henry",
         "Charles", "Thomas", "Robert", "Edward", "David"]
VERBS = ["moved", "went", "went back", "journeyed", "travelled"]
LOCATIONS = ["bathroom", "hallway", "garden", "office", "bedroom", "kitchen"]
TASKS = ("qa1", "repeat_random", "repeat_link")
CUE = 3            # characters of a repeated needle that are given, not scored
SLACK = 128        # prefix layouts: the needle starts prefix_len .. prefix_len + SLACK bytes into the input
_CONS, _VOWELS, _LETTERS = "bcdfghjklmnprstvz", "aeiou", "abcdefghijklmnopqrstuvwxyz"


@dataclass
class Pieces:
    """What one sample plants, before it is laid out at a distance."""
    needle: bytes              # evidence block
    control: bytes             # same block with a different answer in the evidence
    tail: int                  # bytes of the block after the end of the evidence (the same in needle and control)
    shots: list[bytes]         # demonstrations; a cell uses the first k
    query: bytes               # question or cue, then the answer
    scored: tuple[int, int]    # [start, end) of the scored bytes inside `query`


def _plain(s: str) -> str:
    """text8 alphabet: lowercase letters and single spaces."""
    return re.sub(r"[^a-z]+", " ", s.lower())


def _qa1(rng: random.Random, srng: random.Random, max_shots: int, n_facts: int, plain: bool,
         names: list[str] | None = None) -> Pieces:
    fmt = _plain if plain else (lambda s: s)
    names = names or rng.sample(NAMES, n_facts)
    locs = rng.sample(LOCATIONS, n_facts + 1)                   # distinct locations; the last one is the control's
    ask = rng.randrange(n_facts)
    facts = [f" {n} {rng.choice(VERBS)} to the {l}." for n, l in zip(names, locs)]
    ctl = list(facts)
    ctl[ask] = facts[ask].replace(f"the {locs[ask]}.", f"the {locs[-1]}.")
    sep = " " if plain else "\n\n"
    head = fmt(f"{sep}Where is {names[ask]}? ")
    pool = [n for n in NAMES if n not in names]
    srng.shuffle(pool)                                          # one shot per remaining name; a cell uses the first k
    shots = []
    for name in pool:
        loc = srng.choice(LOCATIONS)
        shots.append(fmt(f"{sep}{name} {srng.choice(VERBS)} to the {loc}. Where is {name}? {loc}").encode())
    # The evidence ends after the full stop of the asked fact (in plain text, after the space that replaces it).
    # A space closes the block; in plain text the last full stop has already become that space.
    end = "" if plain else " "
    after = "".join(facts[ask + 1:])
    tail = max(0, len(fmt(after)) - 1) if plain else len(after) + 1
    return Pieces(needle=(fmt("".join(facts)) + end).encode(), control=(fmt("".join(ctl)) + end).encode(), tail=tail,
                  shots=shots[:max_shots], query=(head + locs[ask]).encode(), scored=(len(head), len(head) + len(locs[ask])))


def _word(rng: random.Random) -> str:
    syl = [rng.choice(_CONS) + rng.choice(_VOWELS) + (rng.choice(_CONS) if rng.random() < 0.4 else "")
           for _ in range(rng.choice([2, 3]))]
    return "".join(syl).capitalize()


def _needle(rng: random.Random, link: bool) -> str:
    return f"[[{_word(rng)} {_word(rng)}]]" if link else "".join(rng.choice(_LETTERS) for _ in range(12))


def _repeat(rng: random.Random, srng: random.Random, max_shots: int, link: bool) -> Pieces:
    needle, other = _needle(rng, link), _needle(rng, link)
    off, close = (2, 2) if link else (0, 0)                     # "[[" before the name, "]]" after it
    while other[off:off + CUE] == needle[off:off + CUE]:        # the control must not share the cue
        other = _needle(rng, link)
    shots = [f" {n} {n}".encode() for n in (_needle(srng, link) for _ in range(max_shots))]
    query = f" {needle}"
    return Pieces(needle=f" {needle} ".encode(), control=f" {other} ".encode(), tail=1 + close, shots=shots,
                  query=query.encode(), scored=(1 + off + CUE, len(query) - close))


def make_pieces(task: str, seed: int, i: int, max_shots: int, n_facts: int = 2, plain: bool = False
                ) -> tuple[Pieces, float]:
    """Pieces of sample `i` and its corpus position as a fraction. Deterministic in (task, seed, i); the shots
    come from their own random stream, so `max_shots` does not change the needle or the position."""
    rng, srng = random.Random(f"{seed}:{task}:{i}"), random.Random(f"{seed}:{task}:{i}:shots")
    u = rng.random()
    if task == "qa1":
        return _qa1(rng, srng, max_shots, n_facts, plain), u
    if task == "repeat_random":
        return _repeat(rng, srng, max_shots, link=False), u
    if task == "repeat_link":
        if plain:
            raise ValueError("repeat_link needs capitals and brackets; it is not available with charset: plain")
        return _repeat(rng, srng, max_shots, link=True), u
    raise ValueError(f"unknown task {task!r} ({' | '.join(TASKS)})")


def training_crop(data: bytes, rng: random.Random, length: int, tasks: list[str], pairs: int = 4, min_gap: int = 16,
                  n_facts: int = 2, plain: bool = False, with_queries: bool = False):
    """One fine-tuning input: `length` bytes of corpus text with `pairs` needles and their queries spliced in.
    Returns (sequence, scored spans), and with `with_queries` also each query's [start, end of the scored bytes)
    span, the positions that get global attention.

    Each pair draws its task from `tasks`, the amount of corpus text between its needle and its query
    log-uniformly from `min_gap` to the whole crop, and the query's position uniformly among those that fit.
    Pairs overlap freely, so a needle's distance also contains whatever else was spliced in between. No shots.
    Text continues after each query, so a query's position does not give the task away. The `qa1` pairs of one
    crop are about different people.
    """
    if any(t not in TASKS for t in tasks) or (plain and "repeat_link" in tasks):
        raise ValueError(f"unsupported tasks {tasks} for charset {'plain' if plain else 'bytes'}")
    if pairs * n_facts > len(NAMES):
        raise ValueError(f"pairs * n_facts must be at most {len(NAMES)}")
    names = rng.sample(NAMES, len(NAMES))
    planted = []
    for j in range(pairs):
        task = rng.choice(tasks)
        if task == "qa1":
            p = _qa1(rng, rng, 0, n_facts, plain, names=names[j * n_facts:(j + 1) * n_facts])
            closing = b" " if plain else b"\n\n"
        else:
            p = _repeat(rng, rng, 0, link=task == "repeat_link")
            closing = b" "
        planted.append((p, closing))
    base_len = length - sum(len(p.needle) + len(p.query) + len(c) for p, c in planted)
    if base_len < 2 * min_gap:
        raise ValueError("length is too short for the planted pieces")
    start = rng.randrange(0, len(data) - base_len)
    events = []                                                   # (position in the corpus text, order, bytes, scored span or None)
    for j, (p, closing) in enumerate(planted):
        gap = min(base_len, int(math.exp(rng.uniform(math.log(min_gap), math.log(base_len)))))
        q = rng.randint(gap, base_len)
        events.append((q - gap, 2 * j, p.needle, None))
        events.append((q, 2 * j + 1, p.query + closing, p.scored))
    out, spans, queries, at = bytearray(), [], [], 0
    for pos, _, piece, scored in sorted(events, key=lambda e: e[:2]):
        out += data[start + at:start + pos]
        at = pos
        if scored is not None:
            spans.append((len(out) + scored[0], len(out) + scored[1]))
            queries.append((len(out), len(out) + scored[1]))
        out += piece
    out += data[start + at:start + base_len]
    return (bytes(out), spans, queries) if with_queries else (bytes(out), spans)


def layout(data: bytes, p: Pieces, u: float, distance: int, shots: int, margin: int,
           total_len: int | None = None, prefix_len: int | None = None
           ) -> tuple[bytes, bytes, tuple[int, int]] | None:
    """Lay one sample out. Returns (sequence, control sequence, scored span) or None when the cell cannot be built
    (the shots and the query do not fit in `distance`, or the input does not fit in `total_len`).

    Exactly one of `total_len` (every input has this length, the query ends it, the needle moves with the
    distance) and `prefix_len` (the needle sits about this far into the input, the length grows with the
    distance) is given. The corpus text is anchored at the needle: the text after it is the same for every
    layout and for the control, the text before it absorbs any difference in length. `margin` bounds how far
    from the anchor any layout reads, and must be the same for all cells for the samples to stay paired.
    """
    if (total_len is None) == (prefix_len is None):
        raise ValueError("give exactly one of total_len and prefix_len")
    shot_bytes = b"".join(p.shots[:shots])
    gap = distance - p.tail - len(shot_bytes) - p.scored[0]
    if gap < 0:
        return None
    rest = gap + len(shot_bytes) + len(p.query)
    total = total_len if total_len is not None else prefix_len + distance + SLACK
    anchor = margin + int(u * (len(data) - 2 * margin))
    out = []
    for block in (p.needle, p.control):
        pre = total - len(block) - rest
        if pre < (prefix_len or 0):
            return None
        out.append(data[anchor - pre:anchor] + block + data[anchor:anchor + gap] + shot_bytes + p.query)
    start = total - len(p.query) + p.scored[0]
    return out[0], out[1], (start, start + p.scored[1] - p.scored[0])


@torch.no_grad()
def score(model, seqs: list[bytes], spans: list[tuple[int, int]], device, autocast_dtype: torch.dtype | None = None,
          batch_tokens: int = 32768, queries: list[tuple[int, int]] | None = None) -> dict:
    """Teacher-forced scores on the scored span of each sequence (all sequences the same length).
    `queries` ([start, end) per sequence) is passed as the global_mask of a model with global attention.

    bpc: bits per scored character. acc: share of scored characters that are the model's top prediction.
    em: share of samples with every scored character right, which is what greedy decoding of the span would give.
    """
    was_training = model.training
    model.eval()
    x = torch.tensor([list(s) for s in seqs], dtype=torch.long, device=device)
    g = None
    if queries is not None and getattr(getattr(model, "cfg", None), "global_attention", False):
        g = torch.zeros(x.shape, dtype=torch.bool, device=device)
        for j, (a, b) in enumerate(queries):
            g[j, a:b] = True
    bs = max(1, batch_tokens // x.shape[1])
    bits, hits, n, exact = 0.0, 0, 0, 0
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
            kw = {} if g is None else {"global_mask": g[i:i + bs, :-1]}
            logits = model(xb[:, :-1], **kw).logits.float()
        nll = F.cross_entropy(logits.transpose(1, 2), xb[:, 1:], reduction="none") / math.log(2)
        right = logits.argmax(-1) == xb[:, 1:]
        for j, (a, b) in enumerate(spans[i:i + bs]):          # byte t is predicted at index t - 1
            bits += float(nll[j, a - 1:b - 1].sum(dtype=torch.float64))
            h = int(right[j, a - 1:b - 1].sum())
            hits += h; n += b - a; exact += h == b - a
    model.train(was_training)
    return {"bpc": bits / n, "acc": hits / n, "em": exact / len(seqs)}


def run_benchmark(model, data: bytes, bench: dict, device, autocast_dtype: torch.dtype | None = None,
                  max_seq_len: int | None = None, batch_tokens: int = 32768, log=print) -> dict:
    """Score `model` on every cell of the benchmark config `bench` (see configs/recall_enwik8.yaml).

    Returns {"rows": one dict per cell, "skipped": cells that could not be built, "inputs_sha256": a digest of
    every byte fed to the model, equal across models scored on the same benchmark}.
    """
    seed, n, plain = bench.get("seed", 0), bench["samples"], bench.get("charset", "bytes") == "plain"
    n_facts, max_shots = bench.get("n_facts", 2), max(bench["shots"])
    layouts = bench["layouts"]
    longest = max(l["total_len"] if "total_len" in l else l["prefix_len"] + max(bench["distances"]) + SLACK for l in layouts)
    digest, rows, skipped = hashlib.sha256(), [], []
    for task in bench["tasks"]:
        pieces = [make_pieces(task, seed, i, max_shots, n_facts, plain) for i in range(n)]
        for lay in layouts:
            kind = {k: lay[k] for k in ("total_len", "prefix_len") if k in lay}
            for k in bench["shots"]:
                for d in bench["distances"]:
                    cell = {"task": task, "layout": lay["name"], "shots": k, "distance": d}
                    built = [layout(data, p, u, d, k, longest, **kind) for p, u in pieces]
                    if any(b is None for b in built) or (max_seq_len is not None and len(built[0][0]) > max_seq_len):
                        skipped.append(cell)
                        continue
                    reps, ctls, spans = [b[0] for b in built], [b[1] for b in built], [b[2] for b in built]
                    queries = [(a - p.scored[0], b) for (a, b), (p, _) in zip(spans, pieces)]
                    for s in reps + ctls:
                        digest.update(s)
                    r = score(model, reps, spans, device, autocast_dtype, batch_tokens, queries)
                    c = score(model, ctls, spans, device, autocast_dtype, batch_tokens, queries)
                    row = {**cell, "input_len": len(reps[0]), "n": n,
                           "em": round(r["em"], 4), "control_em": round(c["em"], 4),
                           "acc": round(r["acc"], 4), "control_acc": round(c["acc"], 4),
                           "bpc": round(r["bpc"], 4), "control_bpc": round(c["bpc"], 4),
                           "gain_bits": round(c["bpc"] - r["bpc"], 4)}
                    rows.append(row)
                    log(row)
    return {"rows": rows, "skipped": skipped, "inputs_sha256": digest.hexdigest()}
