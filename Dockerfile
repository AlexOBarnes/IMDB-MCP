FROM astral/uv:python3.12-bookworm-slim

WORKDIR /app

COPY pyproject.toml .
COPY uv.lock .

RUN uv sync

COPY . .

EXPOSE 3000

CMD ["python", "-m", "mcp_server"]
