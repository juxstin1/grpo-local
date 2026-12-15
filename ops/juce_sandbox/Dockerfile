# Shell jail for the JUCE jobs in data/local-jobs-v1: Ubuntu 24.04 + g++ + CMake + Ninja +
# JUCE 9.0.2 (git archive of C:/Users/juxxs/JUCE) + its Linux deps, with the TremoloPlugin
# fixture already built at /work/TremoloPlugin/build. At run time the workspace is bind-mounted
# over /work and a per-episode named volume over /work/TremoloPlugin/build; Docker fills the
# empty volume from this image, so `cmake --build build` only recompiles what the model changed.
# Built by ops/juce_sandbox.py build. Runs networkless like the python:3.12-slim jail.
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        g++ make cmake ninja-build pkg-config python3 ca-certificates \
        libasound2-dev libjack-jackd2-dev ladspa-sdk libcurl4-openssl-dev \
        libfreetype-dev libfontconfig1-dev \
        libx11-dev libxcomposite-dev libxcursor-dev libxext-dev libxinerama-dev \
        libxrandr-dev libxrender-dev libxi-dev \
    && rm -rf /var/lib/apt/lists/*

ADD juce.tar /opt/JUCE
COPY TremoloPlugin /work/TremoloPlugin

# The fixture points at the Windows JUCE checkout; the image build alone uses the Linux copy.
# Regeneration is suppressed so the workspace's (Windows-path) CMakeLists.txt is never re-run.
RUN sed -i 's#"C:/Users/juxxs/JUCE"#"/opt/JUCE"#' /work/TremoloPlugin/CMakeLists.txt \
    && grep -q '"/opt/JUCE"' /work/TremoloPlugin/CMakeLists.txt \
    && cmake -S /work/TremoloPlugin -B /work/TremoloPlugin/build -G Ninja \
             -DCMAKE_SUPPRESS_REGENERATION=ON \
    && cmake --build /work/TremoloPlugin/build \
    && test -x "/work/TremoloPlugin/build/TremoloPlugin_artefacts/Standalone/Tremolo Plugin"

WORKDIR /work
