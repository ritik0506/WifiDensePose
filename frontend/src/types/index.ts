export interface ActivityData {
  timestamp: number;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  csi_data: number[];
}

export interface PoseKeypoint {
  x: number;
  y: number;
  z: number;
  confidence: number;
}

export interface PoseData {
  timestamp: number;
  keypoints: PoseKeypoint[];
  confidence: number[];
}

export interface SystemStatus {
  model_loaded: boolean;
  serial_connected: boolean;
  is_running: boolean;
  samples_processed: number;
  connected_clients: number;
}

export type ConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'error';

export const JOINT_NAMES = [
  'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
  'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
  'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
  'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
] as const;

export const SKELETON_CONNECTIONS: [number, number][] = [
  [0, 1], [0, 2], [1, 3], [2, 4],  // Head
  [5, 6],                          // Shoulders
  [5, 7], [7, 9],                  // Left arm
  [6, 8], [8, 10],                 // Right arm
  [5, 11], [6, 12],                // Torso
  [11, 12],                        // Hips
  [11, 13], [13, 15],              // Left leg
  [12, 14], [14, 16],              // Right leg
];
