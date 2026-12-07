# docker build -t procure-assistant .
# The image holds the service only; it expects a gateway in front of it (see README).
FROM python:3.12-slim
RUN pip install --no-cache-dir uv
WORKDIR /app
# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY procure_assistant ./procure_assistant
RUN uv sync --frozen --no-dev
ENV HOST=0.0.0.0 PORT=8200 LOG_FORMAT=json
EXPOSE 8200
CMD [".venv/bin/procure-assistant"]
