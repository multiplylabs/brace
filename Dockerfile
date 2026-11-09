# Independent recipe; local checks used an existing IsaacLab installation.
FROM nvcr.io/nvidia/isaac-sim:5.1.0
USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential libgl1 libegl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git /opt/IsaacLab && ln -s /isaac-sim /opt/IsaacLab/_isaac_sim
RUN /isaac-sim/python.sh -m pip install 'setuptools<78' wheel toml && \
    for ext in isaaclab isaaclab_assets isaaclab_tasks isaaclab_mimic; do \
      /isaac-sim/python.sh -m pip install --no-build-isolation -e /opt/IsaacLab/source/${ext}; \
    done
WORKDIR /workspace/brace
COPY . .
RUN /isaac-sim/python.sh -m pip install -r requirements.lock && \
    /isaac-sim/python.sh -m pip install --no-deps -e . -e vendor/ProtoMotions
ENV PYTHONPATH=/workspace/brace:/workspace/brace/vendor/ProtoMotions:/workspace/brace/benchmarks:/workspace/brace/benchmarks/eval
ENTRYPOINT ["/isaac-sim/python.sh", "-m", "brace_repro"]
CMD ["--help"]
