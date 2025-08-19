import WebSocket from 'ws';
import { v4 as uuidv4 } from 'uuid';
import { Logger } from '../utils/logger';
import { ClientConnection, WebSocketMessage } from '../types';

export class WebSocketManager {
  private wss: WebSocket.Server;
  private connections: Map<string, ClientConnection> = new Map();

  constructor(port: number) {
    this.wss = new WebSocket.Server({ port });
    this.setupEventListeners();
    Logger.info(`WebSocket server started on port ${port}`);
  }

  private setupEventListeners(): void {
    this.wss.on('connection', (socket: WebSocket) => {
      const connectionId = uuidv4();
      const connection: ClientConnection = {
        id: connectionId,
        socket,
        connectedAt: new Date()
      };

      this.connections.set(connectionId, connection);
      Logger.info(`New WebSocket connection: ${connectionId}`);

      // Send welcome message
      this.sendMessage(connectionId, {
        type: 'connection',
        payload: { 
          connectionId, 
          message: 'Connected successfully' 
        },
        timestamp: new Date()
      });

      socket.on('message', (data: WebSocket.Data) => {
        this.handleMessage(connectionId, data);
      });

      socket.on('close', () => {
        this.handleDisconnection(connectionId);
      });

      socket.on('error', (error: Error) => {
        Logger.error(`WebSocket error for connection ${connectionId}:`, error);
        this.handleDisconnection(connectionId);
      });
    });
  }

  private handleMessage(connectionId: string, data: WebSocket.Data): void {
    try {
      const message = JSON.parse(data.toString()) as WebSocketMessage;
      Logger.debug(`Received message from ${connectionId}: ${message.type}`);

      // Handle different message types
      switch (message.type) {
        case 'ping':
          this.sendMessage(connectionId, {
            type: 'pong',
            payload: { timestamp: new Date() },
            timestamp: new Date()
          });
          break;

        case 'echo':
          this.sendMessage(connectionId, {
            type: 'echo',
            payload: message.payload,
            timestamp: new Date()
          });
          break;

        case 'broadcast':
          this.broadcastMessage({
            type: 'broadcast',
            payload: {
              from: connectionId,
              message: message.payload
            },
            timestamp: new Date()
          }, connectionId);
          break;

        default:
          Logger.warn(`Unknown message type: ${message.type}`);
          this.sendMessage(connectionId, {
            type: 'error',
            payload: { message: 'Unknown message type' },
            timestamp: new Date()
          });
      }
    } catch (error) {
      Logger.error(`Error parsing message from ${connectionId}:`, error as Error);
      this.sendMessage(connectionId, {
        type: 'error',
        payload: { message: 'Invalid message format' },
        timestamp: new Date()
      });
    }
  }

  private handleDisconnection(connectionId: string): void {
    const connection = this.connections.get(connectionId);
    if (connection) {
      this.connections.delete(connectionId);
      Logger.info(`WebSocket disconnected: ${connectionId}`);
      
      // Notify other clients about disconnection
      this.broadcastMessage({
        type: 'user_disconnected',
        payload: { connectionId },
        timestamp: new Date()
      }, connectionId);
    }
  }

  public sendMessage(connectionId: string, message: WebSocketMessage): boolean {
    const connection = this.connections.get(connectionId);
    if (connection && connection.socket.readyState === WebSocket.OPEN) {
      try {
        connection.socket.send(JSON.stringify(message));
        return true;
      } catch (error) {
        Logger.error(`Error sending message to ${connectionId}:`, error as Error);
        this.handleDisconnection(connectionId);
        return false;
      }
    }
    return false;
  }

  public broadcastMessage(message: WebSocketMessage, excludeConnectionId?: string): number {
    let sentCount = 0;
    
    this.connections.forEach((connection, connectionId) => {
      if (connectionId !== excludeConnectionId) {
        if (this.sendMessage(connectionId, message)) {
          sentCount++;
        }
      }
    });

    Logger.debug(`Broadcast message sent to ${sentCount} connections`);
    return sentCount;
  }

  public getConnectionCount(): number {
    return this.connections.size;
  }

  public getConnections(): ClientConnection[] {
    return Array.from(this.connections.values());
  }

  public close(): void {
    this.wss.close();
    Logger.info('WebSocket server closed');
  }
}
