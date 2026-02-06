FROM python:3.11-slim-buster

WORKDIR /app

COPY . /app

RUN pip install -r requirements.txt

RUN python3 -m nltk.downloader stopwords wordnet

CMD ["python3", "backend/main.py"]