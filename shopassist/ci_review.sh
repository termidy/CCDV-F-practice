#!/bin/sh
# CI step: Claude Code reviews the change against the project rules.
DIFF=$(git diff -- '*.py')

claude -p "Review this diff against the project's tool conventions.

$DIFF" \
  --output-format json \
  --json-schema "$(cat review_schema.json)" \
  --permission-mode dontAsk \
  > review.json

python -c "
import json, sys
try:
    result = json.load(open('review.json'))
except ValueError:
    result = {}
review = result.get('structured_output')
if result.get('is_error') or review is None:
    print('The review did not finish:', result.get('result', 'no JSON output'))
    sys.exit(2)
print(review['verdict'], '-', review['reason'])
if review['verdict'] != 'approve':
    sys.exit(1)
"
