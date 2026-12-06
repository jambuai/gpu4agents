#!/bin/bash
# Installs what server.py needs for $JAMBU_TASK on top of the image's PyTorch.
# The torch build the image ships is pinned as a constraint, so pip never
# swaps it for one built against another CUDA.
set -eu

PY=$(command -v python3 || command -v python)

# The image is picked for the primary engine, not for us — a services config
# can land an hf server on a primary's image (llama.cpp's server-cuda, say)
# that never promised Python came with pip, let alone PyTorch. ensurepip is
# the fast, offline path when the distro kept it; apt and get-pip.py are the
# fallbacks for the Debian/Ubuntu-slim images that strip it out.
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  echo "jambu-serve: $PY has no pip (image wasn't built for Python); bootstrapping one"
  "$PY" -m ensurepip --upgrade -q 2>/dev/null \
    || (command -v apt-get >/dev/null 2>&1 && apt-get update -qq && apt-get install -y -qq python3-pip) \
    || curl -fsSL https://bootstrap.pypa.io/get-pip.py | "$PY" -
fi

case "${JAMBU_TASK:-auto}" in
  chat) packages="transformers accelerate" ;;
  embeddings) packages="sentence-transformers transformers accelerate" ;;
  image) packages="diffusers transformers accelerate" ;;
  transcription) packages="transformers accelerate soundfile" ;;
  speech) packages="transformers accelerate soundfile" ;;
  *) packages="transformers accelerate diffusers sentence-transformers soundfile" ;;
esac
# brotli>=1.2: huggingface_hub downloads through httpx2, which calls brotli's
# output_buffer_limit; the PyTorch image's conda brotli 1.1 lacks it and every
# weight download died with "process() takes no keyword arguments".
packages="$packages safetensors sentencepiece protobuf huggingface_hub pillow brotli>=1.2 ${JAMBU_PACKAGES:-}"

constraints=$(mktemp)
"$PY" - > "$constraints" <<'EOF'
import importlib.metadata as metadata
for name in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        pass
EOF
# "on top of the image's PyTorch" assumed one was already there to pin as a
# constraint; a primary-only image (see the pip-bootstrap comment above) has
# none, so there's nothing to pin and transformers would otherwise install
# with no backend to actually run a model on. Ask for a fresh one instead.
grep -q '^torch==' "$constraints" || packages="$packages torch"

# Debian/Ubuntu 23.10+'s system python3 refuses `pip install` outside a venv
# (PEP 668) unless told this process owns the whole environment - true here,
# this container exists only to serve one model. Older pip lacks the flag
# entirely, so only pass it when install --help actually lists it.
break_system_packages=""
if "$PY" -m pip install --help 2>/dev/null | grep -q -- '--break-system-packages'; then
  break_system_packages="--break-system-packages"
fi

echo "jambu-serve: installing $packages"
run_pip() {
  # shellcheck disable=SC2086 - the package list/flag are meant to split
  PIP_ROOT_USER_ACTION=ignore "$PY" -m pip install --quiet --no-cache-dir \
    --disable-pip-version-check $break_system_packages -c "$constraints" $packages
}
# Several model servers on one instance each run this into the SAME environment,
# concurrently. Two pip installs writing the same site-packages race and leave a
# half-written package that fails to import, so a secondary server crashes before
# it ever binds its port. flock makes the installs take turns; by the time the
# second runs, the shared packages are already satisfied and it only adds its own.
if command -v flock >/dev/null 2>&1; then
  ( flock 9; run_pip ) 9>/tmp/jambu-serve-install.lock
else
  run_pip
fi
rm -f "$constraints"
