"""
CSI Serial Reader Service
"""

import serial
import serial.tools.list_ports
import re
import numpy as np
from typing import Optional, List
from dataclasses import dataclass


@dataclass
class CSIPacket:
    """Parsed CSI data packet."""
    timestamp: float
    rssi: int
    amplitude: List[float]
    raw_data: List[int]


class CSIReader:
    """Service for reading CSI data from ESP32 via serial."""
    
    def __init__(
        self,
        port: str,
        baud_rate: int = 115200,
        timeout: float = 1.0
    ):
        self.port = port
        self.baud_rate = baud_rate
        self.timeout = timeout
        self.serial: Optional[serial.Serial] = None
        self.is_connected = False
    
    @staticmethod
    def list_ports() -> List[str]:
        """List available COM ports."""
        return [p.device for p in serial.tools.list_ports.comports()]
    
    def connect(self) -> bool:
        """Establish serial connection."""
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=self.timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE
            )
            self.is_connected = True
            return True
        except serial.SerialException as e:
            print(f"[ERROR] Serial connection failed: {e}")
            self.is_connected = False
            return False
    
    def disconnect(self) -> None:
        """Close serial connection."""
        if self.serial and self.serial.is_open:
            self.serial.close()
        self.is_connected = False
    
    def read_line(self) -> Optional[str]:
        """Read a single line from serial port."""
        if not self.is_connected or not self.serial:
            return None
        try:
            line = self.serial.readline()
            if line:
                return line.decode('utf-8', errors='ignore').strip()
        except serial.SerialException:
            self.is_connected = False
        return None
    
    def parse_csi(self, line: str) -> Optional[CSIPacket]:
        """Parse CSI data from ESP32-CSI-Tool format."""
        if not line or "CSI_DATA" not in line:
            return None
        
        try:
            # Extract array of values
            match = re.search(r'\[([^\]]+)\]', line)
            if not match:
                return None
            
            values_str = match.group(1)
            raw_values = [
                int(v.strip()) for v in values_str.split(',')
                if v.strip().lstrip('-').isdigit()
            ]
            
            # Convert I/Q to amplitude
            if len(raw_values) % 2 == 0:
                amplitude = []
                for i in range(0, len(raw_values), 2):
                    amp = np.sqrt(raw_values[i]**2 + raw_values[i+1]**2)
                    amplitude.append(float(amp))
            else:
                amplitude = [float(v) for v in raw_values]
            
            # Extract RSSI if present
            rssi_match = re.search(r'rssi[=:]\s*(-?\d+)', line, re.IGNORECASE)
            rssi = int(rssi_match.group(1)) if rssi_match else 0
            
            import time
            return CSIPacket(
                timestamp=time.time(),
                rssi=rssi,
                amplitude=amplitude,
                raw_data=raw_values
            )
            
        except (ValueError, IndexError) as e:
            return None
    
    def read_csi(self) -> Optional[CSIPacket]:
        """Read and parse a CSI packet."""
        line = self.read_line()
        if line:
            return self.parse_csi(line)
        return None
