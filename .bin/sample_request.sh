curl -X POST "http://localhost:8003/api/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Who is Albert Einstein?",
    "max_new_tokens": 128,
    "temperature": 0.7
  }'
