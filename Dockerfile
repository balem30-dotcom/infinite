FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY nvidia_mcp.py .
ENV HOST=0.0.0.0 PORT=8000 HOSTED=1
EXPOSE 8000
CMD ["python", "nvidia_mcp.py"]
