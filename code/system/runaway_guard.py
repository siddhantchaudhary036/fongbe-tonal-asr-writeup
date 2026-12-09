"""Runaway guard: a last, conservative pass on decoded text (numpy-free, standard library only).

collapse_loops(text, max_repeat): any unit of 1-4 consecutive words repeated back to back MORE than max_repeat times
is cut to max_repeat copies. Fongbe reduplicates for real ("dɛ̌dɛ̌ dɛ̌dɛ̌", "káká káká"; training references repeat a
unit up to 5 times), so the threshold is set where no training reference is touched (measured per recipe; LOG). It is
insurance against a decoder loop, not a gain source: on 2026-11-29 the "runaway" outputs were spoken-number clips
(digits deleted from the references), which the [NUM] training token addresses.
max_repeat <= 0 = off.
"""
from __future__ import annotations


def collapse_loops(text: str, max_repeat: int) -> str:
    if max_repeat <= 0:
        return text
    w = text.split()
    for n in (1, 2, 3, 4):
        out, i = [], 0
        while i < len(w):
            unit = w[i:i + n]
            r = 1
            while len(unit) == n and w[i + r * n:i + (r + 1) * n] == unit:
                r += 1
            if r > max_repeat:
                out += unit * max_repeat
                i += r * n
            else:
                out.append(w[i])
                i += 1
        w = out
    return " ".join(w)


def _self_test() -> None:
    assert collapse_loops("a b b b b b b b c", 5) == "a b b b b b c"
    assert collapse_loops("x ago ago ago ago ago ago ago", 5) == "x ago ago ago ago ago"
    assert collapse_loops("u v u v u v u v u v u v u v z", 5) == "u v u v u v u v u v z"
    assert collapse_loops("dɛ̌dɛ̌ dɛ̌dɛ̌ káká káká", 5) == "dɛ̌dɛ̌ dɛ̌dɛ̌ káká káká"
    assert collapse_loops("a a a a a a a a", 0) == "a a a a a a a a"
    print("runaway_guard: self-test OK")


if __name__ == "__main__":
    _self_test()
