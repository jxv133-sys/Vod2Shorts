# Pinned (December 2026): each new release of this image would otherwise redo every
# step below. To get system updates, put in a newer digest now and then.
FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

# Every Python package has a ready-made build, so no compiler is needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgomp1 \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python packages, in their own step so that code changes don't reinstall them.
# The cache keeps the downloads for when requirements.txt does change.
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache \
    pip install -q --root-user-action=ignore uv==0.14.0 \
    && UV_LINK_MODE=copy uv pip install --system --compile-bytecode -r requirements.txt

# YouTube and Twitch change often. For the newest yt-dlp only:
#   docker compose build --build-arg YTDLP_REFRESH=$(date +%F)
ARG YTDLP_REFRESH=
RUN --mount=type=cache,target=/root/.cache \
    echo "yt-dlp refresh: $YTDLP_REFRESH" && uv pip install --system -U yt-dlp

# Copy source code
COPY . .

# Create directories that will be mounted as volumes
RUN mkdir -p uploads output

EXPOSE 6800

CMD ["python3", "web_server.py"]
