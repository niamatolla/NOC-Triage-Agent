# Same Python as CI and the recording.
FROM python:3.11-slim
WORKDIR /app

# Exact versions, in their own layer: editing the code does not reinstall them.
COPY constraints.txt ./
RUN pip install --no-cache-dir -r constraints.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

COPY scenarios ./scenarios
COPY fixtures ./fixtures
COPY eval_data ./eval_data

EXPOSE 8000
CMD ["uvicorn", "noc_triage.agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
