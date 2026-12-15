FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 TZ=Asia/Shanghai UV_SYSTEM_PYTHON=1
RUN pip install --no-cache-dir uv
WORKDIR /desk
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project -o /tmp/req.txt && uv pip install --system -r /tmp/req.txt
COPY . .
ENV PYTHONPATH=/desk
# 云上状态（数据、账本、报告、监控结果）全部放在挂载的 GCS 桶里
ENV DESK_DATA=/state/data DESK_STATE=/state/paper DESK_REPORTS=/state/reports DESK_RESULTS=/state/results
CMD ["python", "-m", "desk.jobs"]
