# Deploying the web tool

The Domaino web tool runs as a **Docker Space** on Hugging Face:

<https://huggingface.co/spaces/erkmenerken/domaino>

The app itself is served from `https://erkmenerken-domaino.hf.space`. That is the
address to link or put behind a QR code: the `huggingface.co/spaces/...` page is
a wrapper that loads the same app in an iframe behind several seconds of its own
telemetry.

Everything the Space needs is assembled from this repository by
[`deploy/huggingface/build_space.sh`](../deploy/huggingface/build_space.sh). The
Space holds no source of its own.

## Prerequisites

**A Hugging Face PRO account ($9/month).** Since mid-2026 only *Static* Spaces
are free, and a Static Space serves files to the browser with no server-side
Python, so it cannot run ESM-2. Gradio and Docker Spaces both require a paid
plan. The free alternative is a Gradio Space on ZeroGPU, which needs an account
older than 30 days and gives 5 minutes of GPU time per day shared across all
visitors; it would also mean rewriting the interface as a Gradio app.

The hardware itself is free: **CPU basic** (2 vCPU, 16 GB) costs nothing on top
of the subscription, and is what the timings below were measured on.

## Deploying

```bash
# 1. Create the Space at https://huggingface.co/new-space
#       SDK: Docker -> Blank      Hardware: CPU basic      Visibility: Public
# 2. Create a WRITE token at https://huggingface.co/settings/tokens
~/.conda/envs/domaino/bin/hf auth login

# 3. Assemble and upload
cd /scratch/erkmenerken22/Domaino/Domaino
bash deploy/huggingface/build_space.sh /scratch/erkmenerken22/domaino-space
~/.conda/envs/domaino/bin/hf upload spaces/<user>/domaino /scratch/erkmenerken22/domaino-space .
```

Use `hf upload`, not git: this cluster has no `git-lfs`, and the 44 MB checkpoint
is far over the 10 MB the Hub accepts as a plain git file. `hf upload` resumes if
it is interrupted.

A build that changes `requirements.txt` takes 5-10 minutes; one that changes only
`src/` reuses the cached layers and is quicker. After the build the container
still spends about a minute loading the checkpoint and running its warm-up
prediction before the port opens.

## What gets shipped

`build_space.sh` copies `src/domaino` (minus the training package), `web/app`,
the encoder config, the API schema, and the released checkpoint from
`release_v1.0/domaino_t46.pt`, whose SHA-256 it verifies before copying.
Publishing the wrong weights would be silent -- the service would start and
answer, just not with the model the paper reports -- so that check is not
optional.

## Four things that are easy to get wrong

Each of these failed in deployment, and each failed *silently* or with a
misleading symptom. They are recorded because the same mistakes are easy to make
again.

**`jsonschema` is a runtime dependency.** The service validates every response
against the published schema before sending it. The import sits inside
`Contract.validator()`, not at module level, so the server starts up looking
perfectly healthy and only returns 500 once an endpoint is called. The interface
then reports "API offline".

**`docs/api/domaino-api-v1.json` is not documentation.** It is the schema above,
read from a fixed path at startup. Leaving it out of the image raises
`FileNotFoundError` before the server binds.

**The server must speak HTTP/1.1.** `BaseHTTPRequestHandler` defaults to
HTTP/1.0, which closes the connection after each response. Served directly that
is merely slow, which is why it passes every local test. Behind the reverse proxy
that fronts a Space, the follow-up requests for the page's own stylesheet and
scripts are dropped, the browser renders an empty page, and the server logs only
the one `GET /`. `app.py` now sets `protocol_version` and sends a
`Content-Length` on every response, including empty ones.

**Do not pre-load ESM-2 in the Dockerfile.** Baking the weights into the image is
right -- it keeps cold starts short -- but calling
`esm.pretrained.esm2_t33_650M_UR50D()` also `torch.load`s the 2.5 GB checkpoint
and instantiates the model beside it, over 5 GB at peak. The build container
cannot give that and is OOM-killed with no traceback: the build log simply stops.
The Dockerfile fetches the two files directly into the cache path the loader
reads instead.

## Reading the logs

Neither log is visible without authentication:

```bash
TOK=$(cat ~/.cache/huggingface/token)
curl -sN -H "Authorization: Bearer $TOK" \
  https://huggingface.co/api/spaces/<user>/domaino/logs/build
curl -sN -H "Authorization: Bearer $TOK" \
  https://huggingface.co/api/spaces/<user>/domaino/logs/run
```

`logs/run` is a stream that stays open; it shows startup lines and one line per
HTTP request, which is the fastest way to tell a server fault from a network one.

## Operational notes

**The Space sleeps when idle** on free hardware and takes about a minute to wake.
Before a demo or a poster session, open it ten minutes ahead and leave a tab on
it.

**Koç University's network blocks `*.hf.space`.** DNS resolves but TCP to port 443
never connects, from the cluster and over the campus VPN alike. The symptom is
confusing: `huggingface.co` loads fine, so the Space page renders and shows
"Running" while the app inside the iframe stays blank, and a blocked cross-origin
frame reports nothing to the parent page's console. The app is reachable from any
other network. Test the venue's wifi before relying on a QR code there.

**Performance** on CPU basic, measured at 2 threads: 76 residues in 1.4 s, 150 in
2.1 s, 300 in 4.3 s, 500 in 8.7 s, plus about a second for the AlphaFold DB
lookup.

## Running it locally instead

No Hugging Face account needed, and it is the better demo when a network is
unreliable:

```bash
PYTHONPATH=src python -m domaino.service --static web/app \
    --checkpoint /path/to/domaino_t46.pt \
    --encoder-config configs/finetune_cath_alphafold.json
```

Then open <http://127.0.0.1:8080/>.
