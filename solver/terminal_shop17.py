from front import digest


def visible_key(v, slot):
    a = v["shop"]["jokers"][slot]
    return digest(
        {f: a.get(f) for f in ("key", "edition", "stickers", "seal", "rank", "suit")}
    )
