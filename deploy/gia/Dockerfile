# syntax=docker/dockerfile:1.7
# Build from longlive-rs root, linux/amd64. The worker image contains the
# repository renderer and a video-only codec, with no CUDA toolkit or Python.
FROM debian:bookworm-slim AS codec
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential pkg-config xz-utils nasm libx264-dev
ADD --checksum=sha256:d1406dea139dba8b99409d78222272fe25fe30cc5dad7e11c70874f45e4ed17f \
    https://ffmpeg.org/releases/ffmpeg-7.1.6.tar.xz /tmp/ffmpeg.tar.xz
WORKDIR /codec
RUN tar -xJf /tmp/ffmpeg.tar.xz --strip-components=1 \
 && rm /usr/lib/x86_64-linux-gnu/libx264.so \
 && ./configure --disable-autodetect --disable-everything --disable-debug --disable-doc \
      --disable-network --disable-ffplay --disable-ffprobe --enable-gpl --enable-libx264 \
      --enable-small --enable-ffmpeg --enable-protocol=file --enable-demuxer=yuv4mpegpipe \
      --enable-muxer=mp4 --enable-decoder=rawvideo --enable-encoder=libx264 \
      --enable-filter=scale,format --pkg-config-flags=--static \
 && make -j4 ffmpeg && install -Ds ffmpeg /out/ffmpeg

FROM rust:1.97-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ca-certificates build-essential pkg-config
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
COPY web/demo.html web/demo.html
COPY assets/ assets/
COPY deploy/gia/ deploy/gia/
RUN sh deploy/gia/install-worker.sh
ENV CARGO_PROFILE_RELEASE_STRIP=symbols CARGO_PROFILE_RELEASE_LTO=thin \
    CARGO_PROFILE_RELEASE_OPT_LEVEL=s CARGO_INCREMENTAL=0
COPY --from=codec /out/ffmpeg /out/ffmpeg
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/src/target \
    GIA_TEST_FFMPEG=/out/ffmpeg cargo test --release --locked -p longlive-cli \
      --no-default-features --bin longlive worker::gia:: \
 && cargo build --release --locked -p longlive-cli --no-default-features --bin longlive \
 && install -Dm755 target/release/longlive /out/longlive

FROM debian:bookworm-slim AS collect
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
      libvulkan1 libglx0 libegl1 libx11-6 libxext6 libstdc++6 zlib1g
COPY --from=build /out /out
COPY deploy/gia/collect.sh /collect.sh
RUN sh /collect.sh

FROM scratch
COPY --from=collect /runtime/ /
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility \
    WGPU_BACKEND=vulkan HOME=/tmp LONGLIVE_MODEL_DIR=/runpod-volume/longlive-rs \
    PATH=/usr/local/bin LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/longlive"]
CMD ["worker"]
