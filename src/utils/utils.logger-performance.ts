import { logger } from './utils.logger';

export class PerformanceLogger {
  private startTime: number;
  private context: Record<string, any>;

  constructor(operation: string, context: Record<string, any> = {}) {
    this.startTime = Date.now();
    this.context = { operation, ...context };
    
    logger.debug('Operation started', this.context);
  }

  public end(additionalContext?: Record<string, any>): void {
    const duration = Date.now() - this.startTime;
    const finalContext = { ...this.context, duration: `${duration}ms`, ...additionalContext };
    
    if (duration > 1000) {
      logger.warn('Slow operation detected', finalContext);
    } else {
      logger.debug('Operation completed', finalContext);
    }
  }
}