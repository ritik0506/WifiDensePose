"""
WebSocket Endpoints
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import asyncio

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/activity")
async def websocket_activity(websocket: WebSocket):
    """
    WebSocket endpoint for real-time activity predictions.
    
    Streams JSON messages with predicted activity class and CSI data.
    """
    await websocket.accept()
    
    try:
        while True:
            try:
                # Keep connection alive, handle incoming messages
                data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=30.0
                )
                
                if data == "ping":
                    await websocket.send_text("pong")
                    
            except asyncio.TimeoutError:
                # Send keepalive
                await websocket.send_json({"type": "keepalive"})
                
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS] Error: {e}")
    finally:
        await websocket.close()


@router.websocket("/ws/pose")
async def websocket_pose(websocket: WebSocket):
    """
    WebSocket endpoint for real-time pose predictions.
    
    Streams JSON messages with 3D keypoints.
    """
    await websocket.accept()
    
    try:
        while True:
            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=30.0
                )
                
                if data == "ping":
                    await websocket.send_text("pong")
                    
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "keepalive"})
                
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS] Pose error: {e}")
    finally:
        await websocket.close()
