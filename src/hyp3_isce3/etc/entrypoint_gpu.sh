#!/bin/bash --login
set -e
# The gpu environment holds only the focus and GCOV workflows' dependencies, so always pass ++process
# (focus_l0b, focus_gcov or gcov); the default, gunw, fails to import here.
pixi run -e gpu python -m hyp3_isce3 "$@"
