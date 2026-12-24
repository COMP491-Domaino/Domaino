# Domaino as a Hugging Face Space (Docker SDK).
#
# The service is standard-library HTTP (src/domaino/service), so nothing here
# installs a web framework; the only heavy dependency is torch, which fair-esm
# needs to run ESM-2.
FROM python:3.11-slim

# A Space runs as uid 1000 and only $HOME is writable. torch.hub downloads
# ESM-2's 2.5 GB of weights at first use, so its cache has to live there.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    TORCH_HOME=/home/user/.cache/torch \
    PYTHONPATH=/home/user/app/src \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2

WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download ESM-2's weights at BUILD time, not at startup. Left to the first
# prediction, every cold start would spend minutes fetching them from
# dl.fbaipublicfiles.com, and a slow or blocked fetch would hang the Space with
# no useful error. Baked into the image, a cold start is just the container
# waking.
#
# Fetch the BYTES only, into the exact cache path fair-esm's loader reads.
# Calling esm.pretrained.esm2_t33_650M_UR50D() here would also torch.load the
# 2.5 GB checkpoint and instantiate the model beside it -- over 5 GB at peak,
# which the build container cannot give, so it is OOM-killed with no traceback.
ENV ESM_URL=https://dl.fbaipublicfiles.com/fair-esm
RUN mkdir -p $TORCH_HOME/hub/checkpoints && \
    python -c "import urllib.request as r,sys; [r.urlretrieve(u, sys.argv[1] + '/' + u.rsplit('/',1)[-1]) for u in sys.argv[2:]]" \
        $TORCH_HOME/hub/checkpoints \
        $ESM_URL/models/esm2_t33_650M_UR50D.pt \
        $ESM_URL/regression/esm2_t33_650M_UR50D-contact-regression.pt && \
    ls -lh $TORCH_HOME/hub/checkpoints && \
    chown -R user $TORCH_HOME

COPY --chown=user src/ src/
COPY --chown=user web/ web/
COPY --chown=user configs/ configs/
COPY --chown=user checkpoints/ checkpoints/
# The service validates every response it emits against the published schema and
# reads it from this fixed path, so the API contract is a runtime dependency,
# not documentation: without it the server raises FileNotFoundError at startup.
COPY --chown=user docs/ docs/

USER user

# 7860 is the port a Space exposes. --host 0.0.0.0 because the request arrives
# from outside the container; the service defaults to loopback, which would
# accept nothing here.
#
# The warm-up prediction at startup pulls ESM-2's weights into memory before
# the first visitor, which on this tier is the difference between a 10-second
# first answer and a two-minute one.
EXPOSE 7860
CMD ["python", "-m", "domaino.service", \
     "--host", "0.0.0.0", "--port", "7860", \
     "--static", "web/app", \
     "--checkpoint", "checkpoints/domaino_t46.pt", \
     "--encoder-config", "configs/finetune_cath_alphafold.json"]
