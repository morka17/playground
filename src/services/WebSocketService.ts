import { WebSocketManager } from '../websocket/WebSocketManager';
import { Logger } from '../utils/logger';

export class WebSocketService {
  private static instance: WebSocketService;
  private wsManager: WebSocketManager | null = null;

  private constructor() {}

  public static getInstance(): WebSocketService {
    if (!WebSocketService.instance) {
      WebSocketService.instance = new WebSocketService();
    }
    return WebSocketService.instance;
  }

  public initialize(port: number): void {
    if (this.wsManager) {
      Logger.warn('WebSocket service already initialized');
      return;
    }

    try {
      this.wsManager = new WebSocketManager(port);
      Logger.info('WebSocket service initialized successfully');
    } catch (error) {
      Logger.error('Failed to initialize WebSocket service:', error as Error);
      throw error;
    }
  }

  public getManager(): WebSocketManager | null {
    return this.wsManager;
  }

  public getConnectionCount(): number {
    return this.wsManager?.getConnectionCount() || 0;
  }

  public broadcastToAll(message: any): number {
    if (!this.wsManager) {
      Logger.warn('WebSocket manager not initialized');
      return 0;
    }

    return this.wsManager.broadcastMessage({
      type: 'server_broadcast',
      payload: message,
      timestamp: new Date()
    });
  }

  public close(): void {
    if (this.wsManager) {
      this.wsManager.close();
      this.wsManager = null;
      Logger.info('WebSocket service closed');
    }
  }
}
