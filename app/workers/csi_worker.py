"""
Background Worker for CSI Processing
"""

import asyncio
from typing import Optional, Callable
import time


class CSIWorker:
    """Background worker for continuous CSI processing."""
    
    def __init__(self, process_fn: Callable, interval: float = 0.1):
        """
        Initialize worker.
        
        Args:
            process_fn: Async function to call repeatedly
            interval: Time between calls in seconds
        """
        self.process_fn = process_fn
        self.interval = interval
        self.is_running = False
        self._task: Optional[asyncio.Task] = None
    
    async def start(self) -> None:
        """Start the worker."""
        if self.is_running:
            return
        
        self.is_running = True
        self._task = asyncio.create_task(self._run())
        print("[Worker] CSI worker started")
    
    async def stop(self) -> None:
        """Stop the worker."""
        self.is_running = False
        
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        
        print("[Worker] CSI worker stopped")
    
    async def _run(self) -> None:
        """Main worker loop."""
        while self.is_running:
            try:
                start = time.time()
                await self.process_fn()
                elapsed = time.time() - start
                
                # Sleep for remaining interval
                sleep_time = self.interval - elapsed
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                    
            except Exception as e:
                print(f"[Worker] Error: {e}")
                await asyncio.sleep(self.interval)
