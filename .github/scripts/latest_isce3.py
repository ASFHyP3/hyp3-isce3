"""Print the newest isce3 release conda-forge has built (CPU) for every platform and Python this project locks."""

import json
import re
import urllib.request


platforms = {'linux-64', 'linux-aarch64', 'osx-64', 'osx-arm64'}
pythons = {'py312', 'py313', 'py314'}
with urllib.request.urlopen('https://api.anaconda.org/package/conda-forge/isce3/files') as response:
    files = json.load(response)
built: dict[str, set[tuple[str, str]]] = {}
for file in files:
    python = re.match(r'py\d+', file['attrs']['build'])
    if python and 'cuda' not in file['attrs']['build']:
        built.setdefault(file['version'], set()).add((file['attrs']['subdir'], python.group()))
# A release reaches platforms at different times, so one missing build rules it out.
needed = {(platform, python) for platform in platforms for python in pythons}
complete = [version for version, builds in built.items() if needed <= builds]
print(max(complete, key=lambda version: tuple(int(part) for part in version.split('.'))))
