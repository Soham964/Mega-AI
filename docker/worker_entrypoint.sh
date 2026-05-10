#!/bin/bash
set -e

echo "Starting Mega AI Background Worker..."

# The worker polls for scheduled eval jobs
python -c "
import asyncio
import logging
import os
import time

logging.basicConfig(level=os.environ.get('LOG_LEVEL', 'INFO'))
logger = logging.getLogger('worker')

async def worker_loop():
    from app.core.db import init_db
    await init_db()
    logger.info('Worker ready - polling for scheduled jobs...')
    
    while True:
        try:
            # In production this would consume from a Redis queue.
            # For now, the worker just keeps the container alive and 
            # handles DB-side housekeeping.
            await asyncio.sleep(30)
            logger.debug('Worker heartbeat')
        except Exception as e:
            logger.error(f'Worker error: {e}')
            await asyncio.sleep(5)

asyncio.run(worker_loop())
"
