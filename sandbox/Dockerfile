# Research sandbox image with the usual scientific Python stack.
#   docker build -t ouroboros-research sandbox/
# then set  [sandbox] image = "ouroboros-research"  in ouroboros.toml.
FROM python:3.12-slim

RUN pip install --no-cache-dir \
        numpy scipy scikit-learn pandas \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && useradd --create-home --uid 1000 researcher

# The harness runs containers as the invoking user with a read-only root filesystem,
# no capabilities and no network (see [sandbox] in ouroboros.toml).
USER researcher
WORKDIR /work
