"""
ESP32 CSI Data Collector

Reads Channel State Information (CSI) data from ESP32-CSI-Tool via serial,
applies Butterworth low-pass filtering, and saves to CSV for training data collection.
"""

import serial
import serial.tools.list_ports
import csv
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_BAUD_RATE = 115200
DEFAULT_TIMEOUT = 1.0
FILTER_ORDER = 4
CUTOFF_FREQUENCY = 0.1  # Normalized cutoff frequency (0 to 1, where 1 is Nyquist)


# =============================================================================
# Serial Connection Functions
# =============================================================================

def list_available_ports() -> list[str]:
    """List all available COM ports."""
    ports = serial.tools.list_ports.comports()
    return [port.device for port in ports]


def connect_serial(
    port: str,
    baud_rate: int = DEFAULT_BAUD_RATE,
    timeout: float = DEFAULT_TIMEOUT
) -> Optional[serial.Serial]:
    """
    Establish a serial connection to the specified COM port.
    
    Args:
        port: COM port name (e.g., 'COM3' or '/dev/ttyUSB0')
        baud_rate: Baud rate for serial communication
        timeout: Read timeout in seconds
        
    Returns:
        Serial connection object or None if connection fails
    """
    try:
        ser = serial.Serial(
            port=port,
            baudrate=baud_rate,
            timeout=timeout,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE
        )
        print(f"[OK] Connected to {port} at {baud_rate} baud")
        return ser
    except serial.SerialException as e:
        print(f"[ERROR] Failed to connect to {port}: {e}")
        return None
    except PermissionError:
        print(f"[ERROR] Permission denied for {port}. Is another program using it?")
        return None


def read_serial_line(ser: serial.Serial) -> Optional[str]:
    """
    Read a single line from the serial port.
    
    Args:
        ser: Active serial connection
        
    Returns:
        Decoded line string or None if read fails
    """
    try:
        line = ser.readline()
        if line:
            return line.decode('utf-8', errors='ignore').strip()
        return None
    except serial.SerialException as e:
        print(f"[ERROR] Serial read error: {e}")
        return None


# =============================================================================
# CSI Parsing Functions
# =============================================================================

def parse_csi_data(line: str) -> Optional[list[int]]:
    """
    Parse CSI amplitude values from ESP32-CSI-Tool output.
    
    Expected format: CSI_DATA,...,[amplitude_values],...
    The amplitude values are typically in a bracketed array.
    
    Args:
        line: Raw serial line from ESP32
        
    Returns:
        List of integer amplitude values or None if parsing fails
    """
    if not line or "CSI_DATA" not in line:
        return None
    
    try:
        # Look for array pattern: [val1,val2,val3,...]
        match = re.search(r'\[([^\]]+)\]', line)
        if match:
            values_str = match.group(1)
            # Parse comma-separated integers
            amplitudes = [int(v.strip()) for v in values_str.split(',') if v.strip().lstrip('-').isdigit()]
            if amplitudes:
                return amplitudes
        
        # Alternative: extract all integers after CSI_DATA marker
        parts = line.split(',')
        for i, part in enumerate(parts):
            if 'CSI_DATA' in part:
                # Try to extract numeric values from remaining parts
                amplitudes = []
                for val in parts[i+1:]:
                    val = val.strip()
                    if val.lstrip('-').isdigit():
                        amplitudes.append(int(val))
                if amplitudes:
                    return amplitudes
                    
        return None
        
    except (ValueError, IndexError) as e:
        print(f"[WARN] Failed to parse CSI data: {e}")
        return None


def compute_amplitude_from_complex(csi_raw: list[int]) -> list[float]:
    """
    Convert raw CSI I/Q pairs to amplitude values.
    
    CSI data often comes as interleaved I,Q pairs.
    Amplitude = sqrt(I^2 + Q^2)
    
    Args:
        csi_raw: Raw CSI values (interleaved I,Q pairs)
        
    Returns:
        List of amplitude values
    """
    if len(csi_raw) % 2 != 0:
        # If odd number, treat as already amplitude values
        return [float(v) for v in csi_raw]
    
    amplitudes = []
    for i in range(0, len(csi_raw), 2):
        real = csi_raw[i]
        imag = csi_raw[i + 1]
        amplitude = np.sqrt(real**2 + imag**2)
        amplitudes.append(amplitude)
    
    return amplitudes


# =============================================================================
# Signal Filtering Functions
# =============================================================================

def create_butterworth_filter(
    cutoff: float = CUTOFF_FREQUENCY,
    order: int = FILTER_ORDER
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a low-pass Butterworth filter.
    
    Args:
        cutoff: Normalized cutoff frequency (0 to 1)
        order: Filter order
        
    Returns:
        Tuple of (b, a) filter coefficients
    """
    b, a = butter(order, cutoff, btype='low', analog=False)
    return b, a


def apply_lowpass_filter(
    data: np.ndarray,
    b: np.ndarray,
    a: np.ndarray
) -> np.ndarray:
    """
    Apply low-pass Butterworth filter to the data.
    
    Uses filtfilt for zero-phase filtering (no phase delay).
    
    Args:
        data: Input signal array (samples x subcarriers)
        b, a: Filter coefficients from create_butterworth_filter
        
    Returns:
        Filtered data array
    """
    if len(data) < 3 * max(len(b), len(a)):
        # Not enough samples for filtfilt, return original
        return data
    
    # Apply filter along time axis (axis=0)
    filtered = filtfilt(b, a, data, axis=0, padtype='even')
    return filtered


# =============================================================================
# CSV Output Functions
# =============================================================================

def create_csv_file(
    output_path: Path,
    num_subcarriers: int
) -> tuple[Path, list[str]]:
    """
    Create CSV file with headers.
    
    Args:
        output_path: Path to output CSV file
        num_subcarriers: Number of CSI subcarriers
        
    Returns:
        Tuple of (file path, header list)
    """
    headers = ['timestamp', 'label']
    headers.extend([f'subcarrier_{i}' for i in range(num_subcarriers)])
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
    
    print(f"[OK] Created CSV file: {output_path}")
    return output_path, headers


def append_to_csv(
    output_path: Path,
    timestamp: str,
    label: str,
    amplitudes: list[float]
) -> None:
    """
    Append a single row of CSI data to the CSV file.
    
    Args:
        output_path: Path to output CSV file
        timestamp: ISO format timestamp
        label: Activity label (e.g., 'walking', 'standing')
        amplitudes: List of filtered amplitude values
    """
    row = [timestamp, label] + [f'{a:.4f}' for a in amplitudes]
    
    with open(output_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)


def save_batch_to_csv(
    output_path: Path,
    timestamps: list[str],
    label: str,
    data: np.ndarray
) -> None:
    """
    Save a batch of filtered CSI data to CSV.
    
    Args:
        output_path: Path to output CSV file
        timestamps: List of timestamps for each row
        label: Activity label
        data: Filtered data array (samples x subcarriers)
    """
    with open(output_path, 'a', newline='') as f:
        writer = csv.writer(f)
        for i, ts in enumerate(timestamps):
            row = [ts, label] + [f'{v:.4f}' for v in data[i]]
            writer.writerow(row)


# =============================================================================
# Main Data Collection Function
# =============================================================================

def collect_csi_data(
    port: str,
    label: str,
    output_file: str = None,
    duration_seconds: float = None,
    num_samples: int = None,
    baud_rate: int = DEFAULT_BAUD_RATE,
    buffer_size: int = 50,
    filter_cutoff: float = CUTOFF_FREQUENCY,
    filter_order: int = FILTER_ORDER
) -> None:
    """
    Main function to collect and process CSI data.
    
    Args:
        port: COM port to connect to
        label: Activity label for the collected data
        output_file: Output CSV filename (auto-generated if None)
        duration_seconds: Collection duration in seconds (None for unlimited)
        num_samples: Number of samples to collect (None for unlimited)
        baud_rate: Serial baud rate
        buffer_size: Number of samples to buffer before filtering
        filter_cutoff: Butterworth filter cutoff frequency
        filter_order: Butterworth filter order
    """
    # Generate output filename if not provided
    if output_file is None:
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f'csi_data_{label}_{timestamp_str}.csv'
    
    output_path = Path(output_file)
    
    # Connect to serial port
    ser = connect_serial(port, baud_rate)
    if ser is None:
        sys.exit(1)
    
    # Create filter coefficients
    b, a = create_butterworth_filter(filter_cutoff, filter_order)
    
    # Data buffers
    data_buffer = []
    timestamp_buffer = []
    csv_initialized = False
    num_subcarriers = None
    sample_count = 0
    
    start_time = datetime.now()
    
    print(f"[INFO] Collecting CSI data with label '{label}'")
    print(f"[INFO] Press Ctrl+C to stop collection")
    print("-" * 50)
    
    try:
        while True:
            # Check termination conditions
            if duration_seconds is not None:
                elapsed = (datetime.now() - start_time).total_seconds()
                if elapsed >= duration_seconds:
                    print(f"\n[INFO] Duration limit reached ({duration_seconds}s)")
                    break
            
            if num_samples is not None and sample_count >= num_samples:
                print(f"\n[INFO] Sample limit reached ({num_samples} samples)")
                break
            
            # Read and parse serial data
            line = read_serial_line(ser)
            if line is None:
                continue
            
            csi_raw = parse_csi_data(line)
            if csi_raw is None:
                continue
            
            # Convert to amplitude
            amplitudes = compute_amplitude_from_complex(csi_raw)
            
            # Initialize CSV on first valid data
            if not csv_initialized:
                num_subcarriers = len(amplitudes)
                output_path, _ = create_csv_file(output_path, num_subcarriers)
                csv_initialized = True
                print(f"[INFO] Detected {num_subcarriers} subcarriers")
            
            # Check for consistent subcarrier count
            if len(amplitudes) != num_subcarriers:
                print(f"[WARN] Inconsistent subcarrier count: {len(amplitudes)} vs {num_subcarriers}")
                continue
            
            # Add to buffer
            timestamp = datetime.now().isoformat()
            data_buffer.append(amplitudes)
            timestamp_buffer.append(timestamp)
            sample_count += 1
            
            # Process buffer when full
            if len(data_buffer) >= buffer_size:
                # Apply filter
                data_array = np.array(data_buffer)
                filtered_data = apply_lowpass_filter(data_array, b, a)
                
                # Save to CSV
                save_batch_to_csv(output_path, timestamp_buffer, label, filtered_data)
                
                print(f"\r[INFO] Samples collected: {sample_count}", end='', flush=True)
                
                # Clear buffers
                data_buffer = []
                timestamp_buffer = []
    
    except KeyboardInterrupt:
        print("\n[INFO] Collection stopped by user")
    
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
    
    finally:
        # Process remaining buffer
        if data_buffer:
            data_array = np.array(data_buffer)
            if len(data_buffer) >= 3 * max(len(b), len(a)):
                filtered_data = apply_lowpass_filter(data_array, b, a)
            else:
                filtered_data = data_array  # Not enough for filtering
            save_batch_to_csv(output_path, timestamp_buffer, label, filtered_data)
        
        # Close serial connection
        if ser and ser.is_open:
            ser.close()
            print("[OK] Serial connection closed")
        
        print(f"[OK] Total samples collected: {sample_count}")
        print(f"[OK] Data saved to: {output_path}")


# =============================================================================
# CLI Interface
# =============================================================================

def main():
    """Command-line interface for CSI data collection."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Collect CSI data from ESP32-CSI-Tool for activity recognition training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python csi_data_collector.py --port COM3 --label walking
  python csi_data_collector.py --port COM3 --label standing --duration 60
  python csi_data_collector.py --port COM3 --label empty --samples 1000
  python csi_data_collector.py --list-ports
        """
    )
    
    parser.add_argument('--port', '-p', type=str,
                        help='COM port (e.g., COM3 or /dev/ttyUSB0)')
    parser.add_argument('--label', '-l', type=str, default='unknown',
                        help='Activity label (e.g., walking, standing, empty)')
    parser.add_argument('--output', '-o', type=str,
                        help='Output CSV filename (auto-generated if not specified)')
    parser.add_argument('--duration', '-d', type=float,
                        help='Collection duration in seconds')
    parser.add_argument('--samples', '-n', type=int,
                        help='Number of samples to collect')
    parser.add_argument('--baud', '-b', type=int, default=DEFAULT_BAUD_RATE,
                        help=f'Baud rate (default: {DEFAULT_BAUD_RATE})')
    parser.add_argument('--buffer', type=int, default=50,
                        help='Buffer size for filtering (default: 50)')
    parser.add_argument('--cutoff', type=float, default=CUTOFF_FREQUENCY,
                        help=f'Filter cutoff frequency 0-1 (default: {CUTOFF_FREQUENCY})')
    parser.add_argument('--list-ports', action='store_true',
                        help='List available COM ports and exit')
    
    args = parser.parse_args()
    
    # List ports if requested
    if args.list_ports:
        ports = list_available_ports()
        if ports:
            print("Available COM ports:")
            for port in ports:
                print(f"  {port}")
        else:
            print("No COM ports found")
        return
    
    # Validate required arguments
    if not args.port:
        # Try to auto-detect
        ports = list_available_ports()
        if len(ports) == 1:
            args.port = ports[0]
            print(f"[INFO] Auto-detected port: {args.port}")
        elif len(ports) > 1:
            print("Multiple COM ports found. Please specify with --port:")
            for port in ports:
                print(f"  {port}")
            sys.exit(1)
        else:
            print("[ERROR] No COM ports found. Connect ESP32 and try again.")
            sys.exit(1)
    
    # Start collection
    collect_csi_data(
        port=args.port,
        label=args.label,
        output_file=args.output,
        duration_seconds=args.duration,
        num_samples=args.samples,
        baud_rate=args.baud,
        buffer_size=args.buffer,
        filter_cutoff=args.cutoff
    )


if __name__ == '__main__':
    main()
