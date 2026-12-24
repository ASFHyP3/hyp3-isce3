FROM ghcr.io/prefix-dev/pixi:latest

# For opencontainers label definitions, see:
#    https://github.com/opencontainers/image-spec/blob/master/annotations.md
LABEL org.opencontainers.image.title="HyP3 isce3 "
LABEL org.opencontainers.image.description="HyP3 plugin for isce3 processing."
LABEL org.opencontainers.image.vendor="Alaska Satellite Facility"
LABEL org.opencontainers.image.authors="username_for_github_actions <email_for@github_actions.com>"
LABEL org.opencontainers.image.licenses="BSD-3-Clause"
LABEL org.opencontainers.image.url="https://github.com/ASFHyP3/hyp3-isce3"
LABEL org.opencontainers.image.source="https://github.com/ASFHyP3/hyp3-isce3"
LABEL org.opencontainers.image.documentation="https://hyp3-docs.asf.alaska.edu"

# Dynamic lables to define at build time via `docker build --label`
# LABEL org.opencontainers.image.created=""
# LABEL org.opencontainers.image.version=""
# LABEL org.opencontainers.image.revision=""

ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=true

RUN apt-get update && apt-get install -y --no-install-recommends git g++ unzip vim patch wget ca-certificates && \
  apt-get clean && rm -rf /var/lib/apt/lists/*


USER 1000
SHELL ["/bin/bash", "-l", "-c"]

WORKDIR /hyp3-isce3/


COPY --chown=1000:1000 pyproject.toml pixi.lock ./


# Install the locked dependencies before the source is copied, so this layer is cached until they change.
# hyp3_isce3 itself is skipped here: it is an editable install of the source, which is not copied yet.
RUN pixi install --frozen -e production --skip hyp3-isce3 && \
  pixi shell-hook --frozen --no-install -e production -s bash >> /home/ubuntu/.profile

# conda-forge has no snaphu for linux-aarch64, so build it from source there, on its own cached layer.
RUN if [ "$(uname -m)" = "aarch64" ]; then pixi run --frozen --no-install -e production install-snaphu; fi

COPY --chown=1000:1000 . .

# Check the lock file against pyproject.toml and install hyp3_isce3.
RUN pixi install --locked -e production

# nisarqa is installed after the last pixi install, which could otherwise remove a package not in the lock.
RUN pixi run --frozen --no-install -e production install-nisarqa


WORKDIR /home/ubuntu/

ENTRYPOINT ["/hyp3-isce3/src/hyp3_isce3/etc/entrypoint.sh"]
CMD ["-h"]
