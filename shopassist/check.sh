claude -p "Can order $1 still be returned? Use the order-check skill." \
  --allowedTools "Skill(order-check)" \
  --output-format stream-json --verbose | python steps.py
