FROM python:3.11-slim

WORKDIR /app

# Install system deps for Obscura (headless browser needs libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    libssl3 libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Obscura (headless browser for web search + screenshots)
RUN curl -sL https://github.com/h4ckf0r0day/obscura/releases/download/v0.2.9/obscura-x86_64-linux.tar.gz -o /tmp/obscura.tar.gz && \
    mkdir -p /tmp/obscura && \
    tar xzf /tmp/obscura.tar.gz -C /tmp/obscura && \
    find /tmp/obscura -name "obscura" -type f -executable -exec cp {} /usr/local/bin/obscura \; && \
    chmod +x /usr/local/bin/obscura && \
    rm -rf /tmp/obscura /tmp/obscura.tar.gz

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY trappy/ ./trappy/
COPY tests/ ./tests/

# Obscura binary path
ENV OBSCURA_BIN=/usr/local/bin/obscura

# Run Trappy
CMD ["python", "-B", "-m", "trappy"]