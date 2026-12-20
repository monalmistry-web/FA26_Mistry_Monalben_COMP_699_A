FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev

COPY . .

EXPOSE 8000 8501

CMD ["uv", "run", "streamlit", "run", "app.py", "--server.address=0.0.0.0"]