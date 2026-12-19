# Build the SIMD searcher, ship it with the Python tools + API/MCP.
#   docker build -t seed-recovery .
#   docker run --rm -p 8766:8766 seed-recovery            # REST API
#   docker run --rm -i seed-recovery python3 mcp_server.py  # MCP stdio
FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ cmake make && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt search.cpp ./
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build -j"$(nproc)"

FROM python:3.12-slim
WORKDIR /app
COPY --from=build /src/build/seed-search ./build/seed-search
COPY *.py README.md README.zh-CN.md AGENTS.md llms.txt LICENSE ./
EXPOSE 8766
CMD ["python3", "api_server.py", "--host", "0.0.0.0", "--port", "8766"]
