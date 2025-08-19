import app from './app';
import { WebSocketService } from './services/WebSocketService';
import prisma from './lib/prisma';
import { logger } from './utils/utils.logger';

// Configuration
const PORT = parseInt(process.env.PORT || '3000', 10);
const WEBSOCKET_PORT = parseInt(process.env.WEBSOCKET_PORT || '3001', 10);

// Graceful shutdown handler
const gracefulShutdown = async (signal: string)  => {
  logger.info(`Received ${signal}. Starting graceful shutdown...`);

  await prisma.$disconnect()
  
  // Close WebSocket connections
  WebSocketService.getInstance().close();
  
  // Close HTTP server
  server.close(() => {
    logger.info('HTTP server closed');
    process.exit(0);
  });

  

  // Force exit after 10 seconds
  setTimeout(() => {
    logger.error('Forceful shutdown after timeout');
    process.exit(1);
  }, 10000);
};

// Start the server
const server = app.listen(PORT, () => {
  logger.info(`🚀 Express server running on http://localhost:${PORT}`);
  logger.info(`📁 Environment: ${process.env.NODE_ENV || 'development'}`);
});

// Initialize WebSocket service
try {
  WebSocketService.getInstance().initialize(WEBSOCKET_PORT);
  logger.info(`🔌 WebSocket server running on ws://localhost:${WEBSOCKET_PORT}`);
} catch (error) {
  logger.error('Failed to start WebSocket server:', error as Error);
  process.exit(1);
}

// Handle server errors
server.on('error', (error: NodeJS.ErrnoException) => {
  if (error.syscall !== 'listen') {
    throw error;
  }

  const bind = typeof PORT === 'string' ? 'Pipe ' + PORT : 'Port ' + PORT;

  switch (error.code) {
    case 'EACCES':
      logger.error(`${bind} requires elevated privileges`);
      process.exit(1);
      break;
    case 'EADDRINUSE':
      logger.error(`${bind} is already in use`);
      process.exit(1);
      break;
    default:
      throw error;
  }
});

// Handle uncaught exceptions
process.on('uncaughtException', (error: Error) => {
  logger.error('Uncaught Exception:', error);
  process.exit(1);
});

process.on('unhandledRejection', async (reason: any, promise: Promise<any>) => {
  logger.error('Unhandled Rejection at:', await promise);
  logger.error('Reason:', reason);
  process.exit(1);
});

// Handle graceful shutdown
process.on('SIGTERM', () => gracefulShutdown('SIGTERM'));
process.on('SIGINT', () => gracefulShutdown('SIGINT'));
