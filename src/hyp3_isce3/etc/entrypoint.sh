#!/bin/bash --login
set -e
pixi run -e production python -m hyp3_isce3 "$@"
