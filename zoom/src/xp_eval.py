"""Independent readback of words, retained passages, exposed text and answer changes."""

import numpy as np

from .azalea_scope import spread
from .guten import WIDTHS, WORD
from .scope_pair import check
from .xp_budget import NATIVE, labels
from .xp_place import NATIVE_FIELDS

CLOSED = tuple("closed__" + x for x in NATIVE)
LEXICAL = "lexical__grouped"
RAW = (*NATIVE_FIELDS, "hit", "over48", "over112", "over224", "closed48", "closed112", "closed224")
BOOK = (
    "literal",
    "words",
    "pieces",
    "markers",
    "guarded",
    "broken",
    "partial",
    "empty",
    "placed",
    "outside",
    "outside_used",
    "needs_outside",
    "lost_words",
    "retreat",
    "lost",
    "ever_lost",
    "retreat_ever",
)
SUPPLY = ("present", "five", "sentences48", "sentences112", "sentences224")
WORK = ("words", "tokens", "empty", "agreements", "lost_words", "retreat", "retreat_ever")
PAIRS = (
    "complete",
    "direction",
    "changed",
    "identical",
    "score_drift",
    "vote_drift",
    "stable_correct",
    "stable_changed",
)
OUTCOMES = ("available", "quartets", "accuracy", "paraphrase4", "scope4", "affirmative4", *PAIRS)


def methods(book):
    base = labels(book)
    return (*base, *CLOSED) if book else (*base, LEXICAL, *CLOSED)


def native_views(audit, visible, item, answer=""):
    """Match only entire substrings inside a single returned run of one input passage."""
    check(audit.shape == (2, len(NATIVE_FIELDS)) and visible.shape[1:] == (4,))
    t = visible[:, 0]
    check(
        np.isin(t, [0, 1]).all()
        and (visible[:, 1] >= 0).all()
        and (visible[:, 1] < len(item.texts)).all()
    )
    hits = np.zeros(2, dtype=int)
    for k in range(2):
        words = cut = 0
        for j, text in enumerate(item.texts):
            indices = (t == k) & (visible[:, 1] == j)
            span = visible[indices, 2:]
            mask = np.zeros(len(text), bool)
            prior = -1
            for u, v in span:
                check(0 <= u < v <= len(text) and (prior < 0 or text[prior:u].strip()))
                mask[u:v] = True
                prior = v
                if answer and answer in text[u:v].lower():
                    hits[k] = 1
            prefix = np.r_[0, np.cumsum(mask)]
            for w in WORD.finditer(text):
                a, b = w.span()
                n = prefix[b] - prefix[a]
                words += int(n > 0)
                cut += int(0 < n < b - a)
        check(words == audit[k, 0] and cut == audit[k, 1])
    out = np.column_stack((audit, hits, audit[:, 0, None] > WIDTHS, audit[:, 5, None] > WIDTHS))
    check(out.shape == (2, len(RAW)))
    return out


def loss(keep, lengths):
    check(keep.ndim == 3 and keep.shape[1:] == (3, len(lengths)) and keep.dtype == bool)
    units = np.zeros(keep.shape[:2], dtype="i8")
    units[:, 1:] = (keep[:, :-1] & ~keep[:, 1:]) @ lengths
    retreat = units > 0
    return units, retreat, np.logical_or.accumulate(retreat, axis=1)


def grade_book(shelf, guard, mark, spans, item, entry):
    from .azalea_grade import TERMS, readout

    cuts, extra, mask, touched, audit, visible = entry
    narrow = np.array([i in item.addresses for i in range(len(shelf.chunks))])
    check(all(shelf.chunks[j] == t for j, t in zip(item.addresses, item.texts, strict=True)))
    check(all(guard.close(a, b, True) == (a, b) for a, b in cuts))
    check(all(a < b for a, b in cuts))
    check(sum(v - u for u, v in spread(cuts)) == (cuts[:, 1] - cuts[:, 0]).sum())
    check(
        all(
            np.array_equal(guard.bounds[k : k + 2], x)
            for k, x in zip(guard.sentence[cuts[:, 0]], cuts, strict=True)
        )
    )
    length = (cuts[:, 1] - cuts[:, 0]).astype("i8")
    free = np.asarray(
        [sum(v - u for j, u, v, _ in shelf.window(a, b) if not narrow[j]) for a, b in cuts]
    )
    check(np.array_equal(extra, free))
    raw = native_views(audit, visible, item, mark.target)
    choices = np.concatenate((mask, np.repeat(touched[:, None, :], 3, axis=1)))
    flat = choices.reshape(-1, len(cuts))
    check(len(TERMS) == 9 and TERMS[1:] == BOOK[1:9])
    panels = []
    cache = {}
    for pick in flat:
        k = pick.tobytes()
        if k not in cache:
            runs = spread(cuts[pick])
            row = readout(shelf, guard, runs, mark, spans)
            within = any(narrow[j] and any(u <= a < b <= v for u, v in runs) for a, b, j in spans)
            check(row[0] >= within and not row[5:7].any())
            spill = int(pick @ extra)
            check(row[1] == pick @ length and (not row[0] or within or spill > 0))
            cache[k] = [*row, spill, int(spill > 0), int(row[0] and not within)]
        panels.append(cache[k])
    main = np.asarray(panels, dtype="i8").reshape(len(choices), 3, -1)
    charged, retreat, ever = loss(choices, length)
    hit = main[:, :, 0].astype(bool)
    lost = np.zeros_like(hit)
    lost[:, 1:] = hit[:, :-1] & ~hit[:, 1:]
    check((lost <= retreat).all() and not retreat[: len(mask) // 2].any())
    check((main[: len(mask), :, 1] <= WIDTHS).all())
    check(np.array_equal(main[-2:, 0, 1], audit[:, 5]))
    final = np.concatenate(
        (
            main,
            np.stack(
                (charged, retreat, lost, np.logical_or.accumulate(lost, axis=1), ever), axis=2
            ),
        ),
        axis=2,
    )
    check(final.shape == (len(methods(True)), 3, len(BOOK)))
    # Exact attainable support for the nested word geometry with a known target.
    whole = spread(cuts)
    best = min(
        (
            int(guard.bounds[guard.sentence[b - 1] + 1] - guard.bounds[guard.sentence[a]])
            for a, b, j in spans
            if any(u <= a < b <= v for u, v in whole)
        ),
        default=shelf.n + max(WIDTHS) + 1,
    )
    feasible = best <= np.asarray(WIDTHS)
    check((hit[: len(mask)] <= feasible).all())
    direct = any(mark.target and mark.target in s.lower() for s in item.texts)
    check(not raw[:, RAW.index("hit")].any() or direct)
    reach = np.asarray([bool(spans), direct, *feasible], dtype="i8")
    return final, raw, reach, len(cache)


def restore(text, slots, display, codes):
    """Build word spans afresh. Check every exposed character against the archived display."""
    from .freesia import GAP

    words = list(WORD.finditer(text))
    n = len(words)
    check(slots[0, 0] == 0 and slots[-1, 1] == n and np.array_equal(slots[1:, 0], slots[:-1, 1]))
    check((slots[:, 0] < slots[:, 1]).all() and len(display.text) == len(slots))
    check(display.size == 1 << len(slots) and display.render(display.size - 1) == text)
    power = 1 << np.arange(len(slots))
    result = {}
    for c in np.unique(codes):
        c = int(c)
        check(0 <= c < display.size)
        runs = spread(slots[(c & power) > 0])
        parts = [
            text[words[a].start() if a else 0 : words[b - 1].end() if b < n else len(text)]
            for a, b in runs
        ]
        check(all(len(t.split()) == v - u for (u, v), t in zip(runs, parts, strict=True)))
        value = GAP.join(parts)
        check(display.render(c) == value)
        result[c] = value
    return result


def scope_input(item, entry, display, lex):
    cuts, extra, mask, touched, audit, visible = entry
    check(not extra.any() and len(item.texts) == 1 and len(cuts) <= 12)
    raw = native_views(audit, visible, item)
    power = 1 << np.arange(len(cuts))
    check(lex.shape == (4,) and lex[0] == 0 and lex[-1] == power.sum())
    comp = (lex[1:, None] & power) > 0
    keep = np.concatenate((mask, comp[None], np.repeat(touched[:, None, :], 3, axis=1)))
    length = (cuts[:, 1] - cuts[:, 0]).astype("i8")
    width = keep @ length
    check((width[:-2] <= WIDTHS).all() and np.array_equal(width[-2:, 0], audit[:, 5]))
    ids = keep @ power
    check(np.array_equal(ids[len(mask)], lex[1:]))
    check(np.array_equal(keep, (ids[..., None] & power) > 0))
    check(ids.shape == (len(methods(False)), 3))
    frames = restore(item.texts[0], cuts, display, np.r_[0, ids.ravel()])
    charged, retreat, ever = loss(keep, length)
    check(not retreat[: len(mask) // 2].any() and not retreat[len(mask) :].any())
    common = ids == lex[1:]
    work = np.stack(
        (width, np.zeros_like(width), width == 0, common, charged, retreat, ever), axis=2
    )
    check(work.shape == (*ids.shape, len(WORK)))
    return ids, work, raw, frames


def identical(raw, z, token, truth):
    """Collisions in the actual reader input, and drift in scores when masks share it."""
    from .lilac import structure
    from .lilac_grade import normalized

    groups = structure(raw)
    ids = {p: j for j, p in enumerate(dict.fromkeys(k[0] for k in groups))}
    check(z.shape[:3] == token.shape and len(truth) == len(raw) == len(z))
    votes = z.argmax(-1)
    seen = np.zeros((len(ids), *z.shape[1:3], 5), dtype="i8")
    denom = np.zeros((len(ids), 2), dtype="i8")
    gap = 0.0
    for (p, _), g in groups.items():
        if 0 not in g or 2 not in g:
            continue
        i, j = g[0], g[2]
        same = token[i] == token[j]
        change = votes[i] != votes[j]
        correct = (votes[i] == truth[i]) & (votes[j] == truth[j])
        if normalized(raw[i]["label"]) == normalized(raw[j]["label"]):
            denom[ids[p], 1] += 1
            seen[ids[p], :, :, 3:] += np.stack((correct, change), axis=-1)
            continue
        denom[ids[p], 0] += 1
        check(not (same & ~change & correct).any())
        difference = np.max(np.abs(z[i].astype("d") - z[j]), axis=-1)
        if same.any():
            gap = max(gap, float(difference[same].max()))
        seen[ids[p], :, :, :3] += np.stack((same, same & (difference > 0), same & change), axis=-1)
    return seen, denom, gap


def outcomes(raw, z, token):
    from .clover_grade import aggregate
    from .conda_four import check_records, evaluate, tables
    from .lobelia_grade import pairs

    check(z.shape == (len(raw), 4, len(methods(False)), 3) and np.isfinite(z).all())
    votes = z.argmax(-1)
    events = aggregate(raw, votes)
    quart = tables(raw)
    ev = evaluate(quart, votes)
    check(np.array_equal(ev, check_records(raw, votes)))
    check(np.array_equal(events["values"][:, 1:, :, [0, 3]], ev[..., :2]))
    x = pairs(raw, z)
    seen, cases, gap = identical(raw, z, token, quart["target"])
    check(np.array_equal(cases[:, 0], x["pop"][:, 0]))
    check(np.array_equal(cases.sum(1), events["count"][:, 5]))
    # Order across all saved task panels is cluster x selector x width x metric.
    metrics = np.concatenate(
        (
            events["values"][:, 1:, :, [2, 3, 0]],
            ev[:, :, :, 2:],
            x["pairs"][:, 1:, :, 0],
            seen[:, 1:],
        ),
        axis=3,
    ).transpose(0, 2, 1, 3)
    count = np.column_stack(
        (events["count"][:, [2, 3, 0]], quart["count"][:, 2:], np.repeat(cases, [6, 2], axis=1))
    )
    check(
        len(OUTCOMES) == metrics.shape[-1] == count.shape[1]
        and np.all(metrics <= count[:, None, None])
    )
    check(np.array_equal(metrics[..., 0], events["values"][:, 1:, :, 2].transpose(0, 2, 1)))
    check((metrics[..., 6] + metrics[..., 9] - metrics[..., 11] <= count[:, None, None, 6]).all())
    return dict(
        **events,
        **x,
        metrics=metrics,
        denom=count,
        max_drift=np.array(gap),
        metric_names=np.array(OUTCOMES),
    )
