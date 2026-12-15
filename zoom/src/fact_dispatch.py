"""Compute only required nominations and the chosen transition law."""

from .fact_edges import dispatch, inputs, plans
from .fact_labels import bare
from .two_reader import infer
from .two_titles import collapse, normalized


def direct(frame, table, history, method):
    if not frame.count:
        return ()
    if method == "average":
        return () if frame.right else frame.named
    if method not in ("alias", "observe"):
        raise ValueError(method)
    lower = {t.lower() for t in frame.named}
    if sum(t.lower() in lower for t in table) != len(frame.named):
        return ()
    if not frame.right:
        return frame.named
    rest = tuple(t for t in table if t not in frame.named)
    found = []
    for t in frame.named:
        known = [u for u, n in history.targets(t, frame.left) if u in rest]
        if len(known) == 1:
            found.append(known[0])
            continue
        if method == "observe":
            return ()
        body = normalized(" ".join(table[t]))
        candidate = ""
        for u in rest:
            name = bare(u)
            if (len(name.strip()) >= 3 and name in body) or any(
                len(w) >= 4 and normalized(w) in body for w, _ in history.tags(u)
            ):
                if candidate:
                    return ()
                candidate = u
        if not candidate:
            return ()
        found.append(candidate)
    if len(set(found)) != len(found):
        return ()
    return (*frame.named, *found)


class Dispatcher:
    def __init__(self, forms, history, reader, linker, method):
        self.forms = forms
        self.history = history
        self.reader = reader
        self.linker = linker
        self.method = method

    def choose(self, questions):
        tables = [dict(zip(*collapse(q), strict=True)) for q in questions]
        frames = [
            self.forms.match(q.question, table) for q, table in zip(questions, tables, strict=True)
        ]
        names = [
            direct(f, t, self.history, self.method) for f, t in zip(frames, tables, strict=True)
        ]
        cold = [i for i, f in enumerate(frames) if not f.count]
        todo = [i for i, f in enumerate(frames) if f.count and not names[i]]
        if cold:
            result = self.reader.propose([questions[i] for i in cold], "all_edges")
            for i, p in zip(cold, result, strict=True):
                names[i] = p.titles
        if todo:
            safe = [i for i in todo if not frames[i].right]
            for i in safe:
                names[i] = frames[i].named
            pending = [i for i in todo if frames[i].right]
            data = [inputs(questions[i], frames[i], self.history) for i in pending]
            matrix = plans(self.reader, data)
            scores = infer(self.linker, [a for a, y, z in matrix])
            for i, v, x, (_, y, z) in zip(pending, data, scores, matrix, strict=True):
                order = tuple(tables[i])
                ids = dispatch(v.path, x, y, z, "average")
                names[i] = tuple(order[j] for j in ids)
        return frames, names, cold + todo
