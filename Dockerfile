# The tpt-llm command-line tool in a container.
#
#   docker build -t tpt-llm .
#   docker run --rm -v "$PWD/data:/data" tpt-llm shard build /data/corpus.txt /data/corpus.tpts
#   docker run --rm -v "$PWD/data:/data" tpt-llm train /data/corpus.tpts --arch transformer --steps 100
#
# The image is built without the gpu and cuda features: it needs no GPU and no CUDA.

FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p tpt-llm

FROM debian:bookworm-slim
COPY --from=build /src/target/release/tpt-llm /usr/local/bin/tpt-llm
WORKDIR /data
ENTRYPOINT ["tpt-llm"]
CMD ["help"]
