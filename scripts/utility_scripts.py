def ratio(a, b, default=0.0):
    try:
        return float(a) / float(b) if float(b) != 0 else default
    except Exception:
        return default
