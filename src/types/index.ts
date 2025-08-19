export interface ApiResponse<T = any> {
  success: boolean;
  message: string;
  data?: T;
  error?: string;
}

export interface WebSocketMessage {
  type: string;
  payload: any;
  timestamp: Date;
}

export interface ClientConnection {
  id: string;
  socket: any;
  userId?: string;
  connectedAt: Date;
}
