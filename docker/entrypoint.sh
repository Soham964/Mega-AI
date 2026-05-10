#!/bin/bash
set -e

echo "Starting Mega AI API..."
echo "Database: $DATABASE_URL"
echo "Model: $ANTHROPIC_MODEL"

# Wait for DB to be ready (belt & suspenders beyond healthcheck)
python -c "
import asyncio, sys
from app.core.db import init_db
asyncio.run(init_db())
print('DB initialized')
"

exec "$@"
