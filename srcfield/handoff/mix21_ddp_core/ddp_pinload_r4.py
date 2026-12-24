#!/usr/bin/env python3
"""ddp_pinload_r4.py -- session 11 (2026-12-21): hash-then-exec import of a pinned module (session 8's TOCTOU point; for session 1's wrapper
to load ddp_core_r4 and, if it wishes, an arm entry). The file is read ONCE; the sha256 of exactly those bytes is checked against the pin,
and those same bytes are compiled and executed as the module, so there is no window between hashing and importing. The module records the
sha of the executed bytes in __pinned_sha__ (ddp_core_r4's pin sweep compares it with the pin). Pure stdlib; imports nothing of the project.
    import ddp_pinload_r4 as PL
    core = PL.pinned_import('ddp_core_r4', '<path>/ddp_core_r4.py', '<sha256>')
Raises ImportError on a sha mismatch, or when the name is already loaded from another file / without the same stamp."""
import os, sys, hashlib, importlib.util


def pinned_import(name, path, sha256):
    rp = os.path.realpath(path)
    sha256 = str(sha256).strip().lower()
    with open(rp, 'rb') as f: data = f.read()
    h = hashlib.sha256(data).hexdigest()
    if h != sha256: raise ImportError('pinned import %s: sha256 of %s is %s, pin %s' % (name, rp, h, sha256))
    old = sys.modules.get(name)
    if old is not None:
        if os.path.realpath(getattr(old, '__file__', '') or '') == rp and getattr(old, '__pinned_sha__', None) == h: return old
        raise ImportError('pinned import %s: a module of that name is already loaded (%s, stamp %s)' % (name, getattr(old, '__file__', None), getattr(old, '__pinned_sha__', None)))
    spec = importlib.util.spec_from_loader(name, loader=None, origin=rp)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = rp; mod.__pinned_sha__ = h
    code = compile(data, rp, 'exec', dont_inherit=True)
    sys.modules[name] = mod
    try: exec(code, mod.__dict__)
    except BaseException:
        sys.modules.pop(name, None); raise
    return mod
