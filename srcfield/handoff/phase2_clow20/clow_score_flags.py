#!/usr/bin/env python3
"""phase2_clow20/clow_score_flags.py -- session 2 (2026-12-20): clow_score.py (unchanged, imported) run under the SAME torch backend flags as session 1's
p2_eval job (p2_eval.run -> p2_train.setup -> train_short.set_flags -> h_prefix_r2b_core stage 'A': matmul TF32 off, cuDNN TF32 on, cuDNN deterministic
on, benchmark off), read back and printed (CLOWS_FLAGS ...) before scoring. Reason: score_r2 (1717053) ran with torch defaults (cuDNN deterministic off),
and the PREREG_p2_eval NCC readout is numerically fragile (NCC > 1 artefacts), so the conv algorithm can change readout fields.
Usage: clow_score_flags.py score|xcheck|selftest <clow_score arguments>."""
import os, sys
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = DW + '/srcfield/handoff/phase2_clow20'; S5 = DW + '/srcfield/handoff/session5_state'
for p in (HERE, S5):
    if p not in sys.path: sys.path.insert(0, p)
import clow_score as CS


def main(argv):
    import json, torch
    import h_prefix_r2b_core as R2B
    got = R2B.set_flags(torch.backends, 'A')
    if got != R2B.STAGE_FLAGS['A']: print('CLOWS_REFUSED flags read back %s != %s' % (got, R2B.STAGE_FLAGS['A'])); return 7
    print('CLOWS_FLAGS %s' % json.dumps(dict(got, source='h_prefix_r2b_core stage A (as train_short.set_flags in session 1 p2_eval)', r2b_file=os.path.relpath(R2B.__file__, DW))), flush=True)
    return CS.main(argv)


if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
