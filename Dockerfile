FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY data ./data
RUN pip install --no-cache-dir -e .

EXPOSE 8000

# 运行容器时通过 -e DATA_AGENT_API_KEY=... 注入密钥，不要把 .env 打进镜像
CMD ["uvicorn", "data_agent.server:app", "--host", "0.0.0.0", "--port", "8000"]
