# Use Python 3.8 slim image as base
FROM python:3.8-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy only the necessary files
COPY requirements.txt .
COPY trading_app.py .
COPY Auto_trade*.py .
COPY icon.ico .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install PyQt6
RUN pip install PyQt6

# Set environment variables
ENV QT_QPA_PLATFORM=offscreen
ENV PYTHONUNBUFFERED=1

# Expose port if needed (for future web interface)
EXPOSE 8080

# Run the application
CMD ["python", "trading_app.py"] 