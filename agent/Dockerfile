FROM python:3.12-slim

WORKDIR /app

COPY agent/requirements.txt /app/agent/requirements.txt
RUN pip install --no-cache-dir -r /app/agent/requirements.txt

COPY schema /app/schema
COPY mock-tools /app/mock-tools
COPY agent /app/agent
COPY results.json* README.md /app/

RUN chmod +x /app/agent/start.sh

EXPOSE 8000

CMD ["/app/agent/start.sh"]
