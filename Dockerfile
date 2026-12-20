# Dynamic Human-to-Human Handover Dataset (ICRA 2025, "Learning-based Dynamic
# Robot-to-Human Handover") - headless, CPU-only replication image.
#
# Build (from the repository root):
#   docker build --progress=plain -t osrr/hyeonseong-kim98__dynamic_handover_dataset:demo .
#
# Run the full demo (dataset check, headless MuJoCo R2H replay with the authors'
# IK, and a re-implementation of the paper's nonparametric trajectory generation
# evaluated with stratified 10-fold CV as in Table I):
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#     --name osrr_handover osrr/hyeonseong-kim98__dynamic_handover_dataset:demo
#
# Environment variables (defaults in brackets):
#   DEMO_OUT [a fresh tempfile directory]  where JSON/CSV results are written
#   DEMO_REPLAY_MOTIONS [5]                number of motions replayed in MuJoCo
#   DEMO_SEED [0]                          seed for the stratified k-fold split
# Final line: "[demo] RESULT: PASS" or "[demo] RESULT: FAIL".
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MUJOCO_GL=egl \
    OMP_NUM_THREADS=3 \
    OPENBLAS_NUM_THREADS=3 \
    MAKEFLAGS=-j3

# libgl1/libglib2.0-0: opencv-python (imported by mujoco_parser.py);
# libtk8.6: tkinter (package/helper/slider.py is imported by mujoco_parser.py);
# libglfw3 is not needed (the glfw wheel bundles it) and no window is opened.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libtk8.6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/handover
COPY requirements.txt /opt/handover/requirements.txt
# appnope is macOS-only. package/helper/transformation.py calls np.math.*, which
# NumPy 2 removed, although requirements.txt pins numpy==2.2.6: pin numpy 1.26.4 and
# the last opencv-python wheel built for NumPy 1.x. Everything else at the authors' pins.
RUN grep -v -e '^appnope' -e '^numpy==' -e '^opencv-python==' requirements.txt > /tmp/req.txt \
    && echo 'numpy==1.26.4' >> /tmp/req.txt \
    && echo 'opencv-python==4.10.0.84' >> /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt scikit-learn==1.7.1 \
    && rm /tmp/req.txt

COPY data /opt/handover/data
COPY package /opt/handover/package
COPY notebooks /opt/handover/notebooks
COPY docker /opt/handover/docker

RUN useradd -m -u 1000 demo && chmod +x /opt/handover/docker/run_demo.sh
USER demo
CMD ["/opt/handover/docker/run_demo.sh"]
