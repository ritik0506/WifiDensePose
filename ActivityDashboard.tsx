import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';

// =============================================================================
// Types
// =============================================================================

interface ActivityData {
  timestamp: number;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  csi_data: number[];
}

interface ChartDataPoint {
  index: number;
  value: number;
}

type ConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'error';

// =============================================================================
// Configuration
// =============================================================================

const WS_URL = 'ws://localhost:8000/ws/activity';
const MAX_HISTORY_LENGTH = 100;

// Color mapping for activity states
const ACTIVITY_COLORS: Record<string, { bg: string; text: string; border: string }> = {
  empty: {
    bg: 'bg-green-500',
    text: 'text-green-50',
    border: 'border-green-600',
  },
  standing: {
    bg: 'bg-yellow-500',
    text: 'text-yellow-50',
    border: 'border-yellow-600',
  },
  walking: {
    bg: 'bg-red-500',
    text: 'text-red-50',
    border: 'border-red-600',
  },
  unknown: {
    bg: 'bg-gray-500',
    text: 'text-gray-50',
    border: 'border-gray-600',
  },
};

// =============================================================================
// Custom Hooks
// =============================================================================

function useWebSocket(url: string) {
  const [data, setData] = useState<ActivityData | null>(null);
  const [status, setStatus] = useState<ConnectionStatus>('disconnected');
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | null>(null);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    setStatus('connecting');

    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => {
      setStatus('connected');
      console.log('[WS] Connected to', url);
    };

    ws.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data);
        if (parsed.type === 'keepalive') return;
        setData(parsed);
      } catch (err) {
        console.error('[WS] Parse error:', err);
      }
    };

    ws.onerror = () => {
      setStatus('error');
    };

    ws.onclose = () => {
      setStatus('disconnected');
      reconnectTimeoutRef.current = setTimeout(connect, 3000);
    };
  }, [url]);

  const disconnect = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
    }
    wsRef.current?.close();
    wsRef.current = null;
    setStatus('disconnected');
  }, []);

  useEffect(() => {
    connect();
    return () => disconnect();
  }, [connect, disconnect]);

  return { data, status, reconnect: connect };
}

// =============================================================================
// Components
// =============================================================================

interface StatusIndicatorProps {
  status: ConnectionStatus;
}

function StatusIndicator({ status }: StatusIndicatorProps) {
  const statusConfig = {
    connecting: { color: 'bg-yellow-400', label: 'Connecting...' },
    connected: { color: 'bg-green-400', label: 'Connected' },
    disconnected: { color: 'bg-gray-400', label: 'Disconnected' },
    error: { color: 'bg-red-400', label: 'Error' },
  };

  const config = statusConfig[status];

  return (
    <div className="flex items-center gap-2">
      <span className={`h-3 w-3 rounded-full ${config.color} animate-pulse`} />
      <span className="text-sm text-gray-600">{config.label}</span>
    </div>
  );
}

interface ActivityCardProps {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
}

function ActivityCard({ label, confidence, probabilities }: ActivityCardProps) {
  const normalizedLabel = label.toLowerCase();
  const colors = ACTIVITY_COLORS[normalizedLabel] || ACTIVITY_COLORS.unknown;

  return (
    <div
      className={`
        rounded-2xl p-8 shadow-xl transition-all duration-500 ease-in-out
        ${colors.bg} ${colors.text} border-4 ${colors.border}
      `}
    >
      <div className="text-center mb-6">
        <h2 className="text-lg font-medium opacity-80 mb-2">Current Activity</h2>
        <p className="text-6xl font-bold uppercase tracking-wide">
          {label || 'Unknown'}
        </p>
      </div>

      <div className="text-center mb-6">
        <p className="text-2xl font-semibold">
          {(confidence * 100).toFixed(1)}% confident
        </p>
      </div>

      <div className="space-y-3">
        <h3 className="text-sm font-medium opacity-80">All Probabilities</h3>
        {Object.entries(probabilities).map(([activity, prob]) => (
          <div key={activity} className="flex items-center gap-3">
            <span className="w-20 text-sm capitalize">{activity}</span>
            <div className="flex-1 h-4 bg-white/20 rounded-full overflow-hidden">
              <div
                className="h-full bg-white/80 rounded-full transition-all duration-300"
                style={{ width: `${prob * 100}%` }}
              />
            </div>
            <span className="w-14 text-sm text-right">
              {(prob * 100).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

interface CSIChartProps {
  data: number[];
  history: ChartDataPoint[][];
}

function CSIChart({ data, history }: CSIChartProps) {
  const chartData = data.map((value, index) => ({ index, value }));

  const timeSeriesData = history.map((frame, timeIndex) => {
    const point: Record<string, number> = { time: timeIndex };
    const sampleIndices = [0, Math.floor(frame.length / 4), Math.floor(frame.length / 2), Math.floor(frame.length * 3 / 4)];
    sampleIndices.forEach((idx, i) => {
      if (frame[idx]) {
        point[`sc${i}`] = frame[idx].value;
      }
    });
    return point;
  });

  return (
    <div className="bg-white rounded-2xl shadow-xl p-6 h-full flex flex-col">
      <h2 className="text-lg font-semibold text-gray-800 mb-4">
        WiFi CSI Signal (Live)
      </h2>

      <div className="flex-1 min-h-[200px] mb-6">
        <h3 className="text-sm text-gray-500 mb-2">Current Frame - All Subcarriers</h3>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="index" tick={{ fontSize: 10 }} stroke="#9ca3af" />
            <YAxis tick={{ fontSize: 10 }} stroke="#9ca3af" />
            <Tooltip
              contentStyle={{
                backgroundColor: '#1f2937',
                border: 'none',
                borderRadius: '8px',
                color: '#fff',
              }}
            />
            <Line
              type="monotone"
              dataKey="value"
              stroke="#3b82f6"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="flex-1 min-h-[200px]">
        <h3 className="text-sm text-gray-500 mb-2">Time Series - Sample Subcarriers</h3>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={timeSeriesData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="time" tick={{ fontSize: 10 }} stroke="#9ca3af" />
            <YAxis tick={{ fontSize: 10 }} stroke="#9ca3af" />
            <Tooltip
              contentStyle={{
                backgroundColor: '#1f2937',
                border: 'none',
                borderRadius: '8px',
                color: '#fff',
              }}
            />
            <Line type="monotone" dataKey="sc0" stroke="#ef4444" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="sc1" stroke="#f59e0b" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="sc2" stroke="#10b981" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="sc3" stroke="#8b5cf6" strokeWidth={1.5} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

// =============================================================================
// Main Dashboard Component
// =============================================================================

export default function ActivityDashboard() {
  const { data, status, reconnect } = useWebSocket(WS_URL);
  const [csiHistory, setCsiHistory] = useState<ChartDataPoint[][]>([]);

  useEffect(() => {
    if (data?.csi_data) {
      const newFrame = data.csi_data.map((value, index) => ({ index, value }));
      setCsiHistory((prev) => {
        const updated = [...prev, newFrame];
        if (updated.length > MAX_HISTORY_LENGTH) {
          return updated.slice(-MAX_HISTORY_LENGTH);
        }
        return updated;
      });
    }
  }, [data]);

  const currentLabel = data?.predicted_class || 'Waiting...';
  const currentConfidence = data?.confidence || 0;
  const currentProbabilities = data?.probabilities || {};
  const currentCsiData = data?.csi_data || [];

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-100 to-gray-200 p-6">
      <header className="mb-6 flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold text-gray-800">WiFi Activity Monitor</h1>
          <p className="text-gray-500">Real-time human activity recognition using WiFi CSI</p>
        </div>
        <div className="flex items-center gap-4">
          <StatusIndicator status={status} />
          {status !== 'connected' && (
            <button
              onClick={reconnect}
              className="px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 transition-colors"
            >
              Reconnect
            </button>
          )}
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 h-[calc(100vh-160px)]">
        <div className="lg:col-span-1">
          <ActivityCard
            label={currentLabel}
            confidence={currentConfidence}
            probabilities={currentProbabilities}
          />

          <div className="mt-6 bg-white rounded-2xl shadow-xl p-6">
            <h3 className="text-lg font-semibold text-gray-800 mb-4">Session Stats</h3>
            <div className="grid grid-cols-2 gap-4">
              <div className="text-center p-4 bg-gray-50 rounded-lg">
                <p className="text-2xl font-bold text-blue-600">{csiHistory.length}</p>
                <p className="text-sm text-gray-500">Frames Received</p>
              </div>
              <div className="text-center p-4 bg-gray-50 rounded-lg">
                <p className="text-2xl font-bold text-green-600">{currentCsiData.length}</p>
                <p className="text-sm text-gray-500">Subcarriers</p>
              </div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-2">
          <CSIChart data={currentCsiData} history={csiHistory} />
        </div>
      </div>

      <footer className="mt-6 text-center text-sm text-gray-400">
        WiFi DensePose Project • CSI-based Activity Recognition
      </footer>
    </div>
  );
}
