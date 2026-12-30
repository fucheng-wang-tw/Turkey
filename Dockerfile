FROM python:3.12-slim

# TZ: the bot tells the model the local time
ENV TZ=Asia/Taipei \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LOG_FILE=""

WORKDIR /app

# Dependencies first, so code changes don't reinstall them
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY run.py config.yaml ./
COPY turkey ./turkey

USER 1000:1000
EXPOSE 7777
CMD ["python", "run.py"]
