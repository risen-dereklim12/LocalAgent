curl -X POST "http://localhost:8003/api/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Why does it rain?",
    "max_new_tokens": 48,
    "temperature": 0.7
  }'
