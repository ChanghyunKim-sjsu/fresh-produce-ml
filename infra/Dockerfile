# The web app: API and built pages in one container, CPU only.
# Build from the repository root, after packaging a model into models/:
#   docker build -f infra/Dockerfile -t freshness-web .
#   docker run -p 8080:8080 freshness-web

FROM node:22-slim AS pages
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
COPY docs/why_these_parameters.md ../docs/
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/matplotlib
COPY infra/requirements.txt ./
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .
COPY api ./api
COPY reports ./reports
COPY models ./models
COPY --from=pages /app/web/dist ./web/dist
RUN useradd --create-home app
USER app
# Cloud Run tells the container which port to use.
CMD ["sh", "-c", "exec uvicorn api.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8080}"]
