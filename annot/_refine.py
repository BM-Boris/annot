from bisect import bisect_left, bisect_right
from collections import defaultdict
from numbers import Integral, Real
from re import fullmatch
from warnings import warn

import numpy as np


_ADDUCTS = {
    "pos": {
        "[M+H]+": (1.007276, 1),
        "[M+Na]+": (22.989218, 1),
        "[M+NH4]+": (18.033823, 1),
        "[M+K]+": (38.963158, 1),
    },
    "neg": {
        "[M-H]-": (-1.007276, 1),
        "[M-2H]2-": (-2.014552, 2),
        "[M+Cl]-": (34.969402, 1),
    },
}

_REFERENCE_ADDUCTS = {
    "pos": {
        "[M+2H]2+": (2.014552, 2),
        "[M+3H]3+": (3.021828, 3),
        "[M+2Na-H]+": (44.971160, 1),
        "[M-H2O+H]+": (-17.003289, 1),
    },
    "neg": {"[M+CH3COO]-": (59.013853, 1)},
}


def _lc_adducts(ion_mode, adducts, extra_adducts):
    defaults = _ADDUCTS[ion_mode]
    selected = {k: v for k, v in defaults.items() if adducts is None or k in adducts}
    if extra_adducts is not None:
        if not isinstance(extra_adducts, dict):
            raise ValueError("extra_adducts must map adduct labels to (mass shift, charge).")
        sign = "+" if ion_mode == "pos" else "-"
        for label, pair in extra_adducts.items():
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Expected (mass shift, charge) for {label}.")
            shift, charge = pair
            if (not isinstance(shift, Real) or isinstance(shift, bool) or not np.isfinite(shift)
                    or not isinstance(charge, Integral) or isinstance(charge, bool) or charge < 1):
                raise ValueError(f"Expected a finite mass shift and positive integer charge for {label}.")
            match = fullmatch(r"\[M[^\[\]\s]*\](\d*)([+-])", str(label))
            if not match or match[2] != sign or int(match[1] or 1) != charge:
                raise ValueError(f"Invalid adduct label for {ion_mode} mode and charge {charge}: {label}")
            known = defaults.get(label) or _REFERENCE_ADDUCTS[ion_mode].get(label)
            if known and known != (shift, charge):
                raise ValueError(f"Cannot redefine built-in adduct {label}.")
            selected[label] = (shift, charge)
    if not selected:
        raise ValueError(f"No valid adducts selected. Default adducts: {list(defaults)}")
    return selected


def _distinct_support(options):
    matched = {}

    def assign(adduct, seen):
        for j in sorted(options[adduct]):
            if j in seen:
                continue
            seen.add(j)
            if j not in matched or assign(matched[j], seen):
                matched[j] = adduct
                return True
        return False

    for adduct in sorted(options):
        assign(adduct, set())
    return sorted(matched.values())


def _refine_lc(candidates, rt, time_range, max_ppm_increase):
    groups = defaultdict(list)
    for i in np.argsort(rt):
        for c in candidates[i] or ():
            if c["adduct"]:
                groups[c["name"], c["formula"]].append((rt[i], i, c["adduct"]))

    for i, cs in enumerate(candidates):
        if not cs:
            continue
        for c in cs:
            group = groups[c["name"], c["formula"]]
            options = defaultdict(set)
            if c["adduct"]:
                lo = bisect_left(group, (rt[i] - time_range,))
                hi = bisect_right(group, (rt[i] + time_range, len(rt)))
                for _, j, adduct in group[lo:hi]:
                    if j != i and adduct != c["adduct"]:
                        options[adduct].add(j)
            support = _distinct_support(options)
            c["adduct_list"] = support
            c["adduct_support"] = len(support)
            ions = {c["adduct"], *support}
            c["ranking_support"] = 0 if ions == {"[M+H]+", "[M+NH4]+"} else len(support)

        limit = cs[0]["ppm"] + max_ppm_increase
        cs.sort(key=lambda c: (c["ppm"] > limit, -c["ranking_support"], c["ppm"]))


def _refine_lc_ref(candidates, mz, rt, ion_mode, target, mz_diff, time_range,
                   max_ppm_increase, max_rt_increase):
    source = {**_ADDUCTS[ion_mode], **_REFERENCE_ADDUCTS[ion_mode], **target}
    aliases = {a[1:a.index("]")]: a for a in source}
    aliases.update({a: a for a in source})
    order = np.argsort(mz)
    sorted_mz = mz[order]
    pending = defaultdict(list)
    unsupported = set()

    def normalize(label):
        return aliases.get(str(label).strip().replace(" ", ""))

    def find_hits(i, adduct):
        if adduct is None:
            return {}
        delta, charge = source[adduct]
        neutral = mz[i] * charge - delta
        if neutral <= 0:
            return {}
        hits = {}
        used = {i}
        for other, (shift, z) in target.items():
            pred = (neutral + shift) / z
            if other == adduct or pred <= 0:
                continue
            lo, hi = np.searchsorted(sorted_mz, [pred * (1 - mz_diff), pred * (1 + mz_diff)])
            ids = (j for j in order[lo:hi] if j not in used
                   and abs(rt[j] - rt[i]) <= time_range
                   and abs(mz[j] - pred) / pred < mz_diff)
            j = min(ids, key=lambda j: (abs(mz[j] - pred), abs(rt[j] - rt[i]), j),
                    default=None)
            if j is not None:
                used.add(j)
                hits[other] = (j, float(abs(mz[j] - pred) / pred * 1e6))
        return hits

    for i, cs in enumerate(candidates):
        if not cs:
            continue
        cache = {}
        for c in cs:
            a = normalize(c["adduct"])
            if a is None and c["adduct"]:
                unsupported.add(str(c["adduct"]))
            if a not in cache:
                cache[a] = find_hits(i, a)
            c["adduct_support"] = len(cache[a])
            c["adduct_list"] = sorted(cache[a])

        ppm_limit = cs[0]["ppm"] + max_ppm_increase
        rt_limit = None if max_rt_increase is None else cs[0]["_rt_error"] + max_rt_increase
        cs.sort(key=lambda c: (
            c["ppm"] > ppm_limit or (rt_limit is not None and c["_rt_error"] > rt_limit),
            -c["adduct_support"], c["dist"],
        ))
        for c in cs:
            del c["_rt_error"]

        best = cs[0]
        a = normalize(best["adduct"])
        hits = cache[a]
        group = {a: i, **{b: j for b, (j, _) in hits.items()}}
        for b, (j, ppm) in hits.items():
            if candidates[j]:
                continue
            support = sorted(k for k, v in group.items()
                             if k != b and abs(rt[v] - rt[j]) <= time_range)
            pending[j].append({
                "name": best["name"], "adduct": b, "formula": best["formula"],
                "ppm": ppm, "adduct_support": len(support), "adduct_list": support,
                "anchor_mz": float(mz[i]), "anchor_rt": float(rt[i]), "anchor_adduct": a,
            })

    if unsupported:
        warn("Skipped unsupported reference adducts: " + ", ".join(sorted(unsupported)),
             stacklevel=2)
    for j, cs in pending.items():
        cs.sort(key=lambda c: (-c["adduct_support"], c["ppm"]))
        unique = {}
        for c in cs:
            unique.setdefault((c["name"], c["formula"], c["adduct"]), c)
        candidates[j] = list(unique.values())
    return sorted(pending)
