FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/ data/
COPY outputs/ outputs/

ENV PYTHONUNBUFFERED=1

# Default demo command (you can override this at runtime)
CMD ["python", "-m", "src.eval", "--data", "data/gsm8k_sample.jsonl", "--task_type", "numeric", "--prompt", "base", "--max_items", "20", "--out", "outputs/demo.json"]
