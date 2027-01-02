"""Puts what the scanner measured on one picture into words. Every sentence comes from a number measured on that picture;
nothing is guessed about what the picture shows, because the model cannot say that.

reference.json, next to the model, holds how genuine and AI pictures scored in the final exam, so a score can be compared."""
from __future__ import annotations

import numpy as np

SPOTS = ("top left", "top right", "centre", "bottom left", "bottom right")        # the order of RealDetector.spots
NUMBER = ("none", "one", "two", "three", "four", "all five")
SAYS = {"ai": "“Looks AI-made”", "unsure": "“Not sure”", "real": "“No sign of AI”"}


def part(f: float) -> str:
    """0.4 -> 40%. Small shares are easier to picture as so many in 1,000."""
    if f >= 0.995:
        return "nearly all"
    if f >= 0.0095:
        return f"{100 * f:.0f}%"
    n = round(1000 * f)
    return "almost none" if n == 0 else f"about {n} in 1,000"


def listed(words) -> str:
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def compare(s: float, ref: dict | None, below: bool) -> dict | None:
    """Share of each group in the exam that scored this high or higher, or with `below` this low or lower."""
    if not ref:
        return None
    up = {k: float(np.interp(s, ref["score"], ref["at_least"][k])) for k in ("genuine", "ai", "news")}
    return {k: 1 - v for k, v in up.items()} if below else up


def write(*, score, level, low, high, spots, shared, mark, graphic, doubt, flat, text, label, notes, size, kind, ref) -> dict:
    by_score = lambda v: "ai" if v > high else "unsure" if v > low else "real"
    over = [n for n, v in zip(SPOTS, spots) if v > high]
    top, least = int(np.argmax(spots)), int(np.argmin(spots))
    c = compare(score, ref, score <= low)
    gap = score - high
    points = []

    # 1. the whole picture
    t = f"It scored {score:.2f}. Above {high:.2f} looks AI-made and below {low:.2f} shows no sign of AI."
    if c:
        t += (f" In the final test, {part(c['genuine'])} of {ref['n']['genuine']:,} genuine pictures scored this {'low or lower' if score <= low else 'high or higher'}, "
              f"against {part(c['ai'])} of AI pictures from tools it had never seen.")
        a, b = (c["genuine"], c["ai"]) if score <= low else (c["ai"], c["genuine"])
        if b >= 0.0005 and a / b >= 2:
            times = a / b
            t += f" Scores like this are about {round(times, -1 if times >= 20 else 0):.0f} times more common among {'genuine' if score <= low else 'AI'} pictures."
    points.append(("The whole picture", t))

    # 2. five close-ups
    where = "All five close-ups also pass the AI limit" if len(over) == 5 else "None of the five close-ups passes the AI limit" if not over else \
        f"{NUMBER[len(over)].capitalize()} of five close-ups {'passes' if len(over) == 1 else 'pass'} the AI limit: {listed(over)}"
    t = f"{where}. The {SPOTS[top]} looks most like AI ({spots[top]:.2f}) and the {SPOTS[least]} looks least like it ({spots[least]:.2f})."
    if spots[top] - spots[least] > 3:
        t += " That is a wide gap, so different parts of the picture do not agree."
    points.append(("Close up", t))

    # 3. would a shared copy get the same answer?
    a, b = by_score(score), by_score(shared)
    points.append(("If it is shared", f"VERITAS made a smaller, re-saved copy, like one sent in a chat. The copy scored {shared:.2f}, "
                   + ("so the score would lead to the same answer." if a == b else f"which would change the answer from {SAYS[a]} to {SAYS[b]}. The signal is fragile.")))

    # 4. Google's star
    if mark:
        points.append(("Gemini star", f"Found near the bottom right corner, about {100 * mark['strength']:.0f}% see-through white. Google adds it to pictures its AI makes or edits."))

    # 5. plain areas
    t = f"{100 * flat:.0f}% of it has no texture at all" if flat >= 0.01 else "Less than 1% of it has no texture at all"
    t += ". That is common in screenshots and graphics, though a clear sky or a plain wall can do it too." if flat > 0.25 else ", so it does not look like a screenshot or a graphic."
    if flat > 0.25:
        t += f" {100 * text:.0f}% of the rest looks like text or buttons."
    if graphic:
        t += " Such pictures need stronger signs of AI, and this one did not have them."
    points.append(("Plain areas", t))

    # 6. the file
    told = [n["text"] for n in notes if "Gemini star" not in n["text"] and "says nothing" not in n["text"]]
    none = [] if told else ["no AI label", "no camera details"]
    none += [] if mark else ["no Gemini star detected"]
    points.append(("The file", f"{kind} picture, {size[0]} × {size[1]} pixels" + (f", with {listed(none)}" if none else "") + ". " + " ".join(told)))

    how = "only just" if abs(gap) < 0.5 else "clearly"
    if mark or label:
        said = "Google’s Gemini star is visible in the corner" if mark else "The file itself says AI was used"
        lead = f"{said}, and the picture agrees: it scored {score:.2f}, {how} past the {high:.2f} limit." if level_by(score, high, graphic, doubt) else \
               f"{said}. The picture alone would not have settled it: it scored {score:.2f}, and {high:.2f} is needed."
        note = "Google also adds this star to real photos that were edited with Gemini, and anyone can paste one on." if mark else "Anyone can add or change what a file says about itself."
    elif level == "ai":
        lead = f"It passes the AI limit {'by a small margin' if how == 'only just' else 'clearly'}, and {'all five' if len(over) == 5 else f'{NUMBER[len(over)]} of five'} close-ups agree. The signs are strongest in the {SPOTS[top]}."
        note = ("It is close to the limit, so look for the original before you act on this." if how == "only just" else
                f"It can still be wrong: {part(c['genuine'])} of genuine pictures scored this high too." if c else "It can still be wrong, so look for the original too.")
    elif graphic:
        lead = f"It looks like a screenshot or a graphic: {100 * flat:.0f}% of it is completely plain. VERITAS judges photos best, so it holds back here."
        note = "If it shows a photo, check the original photo instead."
    elif doubt:
        lead = f"As a whole it passes the AI limit, but the close-ups do not back that up: {'none' if not over else f'only {NUMBER[len(over)]}'} of five agree. A blurred background can cause this."
        note = "Look for the original source before you share it."
    elif level == "unsure":
        near = "nearer to AI" if score > (low + high) / 2 else "nearer to genuine"
        lead = f"It falls between the two limits, {near}. " + (f"The {SPOTS[top]} looks most like AI." if over else "No close-up is strong enough to settle it.")
        note = (f"Of genuine pictures, {part(c['genuine'])} scored this high or higher, so this is not proof. Look for the original source." if c else "Look for the original source before you share it.")
    else:
        lead = f"It scored {score:.2f}, {'just' if low - score < 1 else 'well'} below the {low:.2f} limit" + (", and no close-up looks AI-made." if not over else f", although the {listed(over)} {'looks' if len(over) == 1 else 'look'} AI-made close up.")
        note = (f"This is not proof that it is real: {part(c['news'])} of AI pictures from the news scored this low too." if c else "This is not proof that it is real.")
    return dict(lead=lead, points=[dict(title=a, text=b.strip()) for a, b in points], note=note)


def level_by(score, high, graphic, doubt) -> bool:
    return score > high and not graphic and not doubt
