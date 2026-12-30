FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/home/user

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

COPY app.py agent.py database.py retrieval.py tools.py ./
COPY kb/*.md ./kb/
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN chown user:user /home/user/app
USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import os; from urllib.request import urlopen; port = os.getenv('PORT') or '7860'; urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=4)"
CMD ["sh", "-c", "exec uv run --no-project streamlit run app.py --server.address=0.0.0.0 --server.port=\"${PORT:-7860}\" --server.headless=true"]
