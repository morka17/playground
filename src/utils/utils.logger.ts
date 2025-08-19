import winston from 'winston';
import DailyRotateFile from 'winston-daily-rotate-file';
import { ElasticsearchTransport } from 'winston-elasticsearch';
import { AsyncLocalStorage } from 'async_hooks';
import { LogContext, LogEntry, LogLevel } from '../core/types/logging.types';
import { loggingConfig } from '../config/logging.config';

// Context storage for request correlation
const contextStorage = new AsyncLocalStorage<LogContext>();

class Logger {
  private winston: winston.Logger;
  private config: typeof loggingConfig;

  constructor() {
    this.config = loggingConfig;
    this.winston = this.createWinstonLogger();
  }

  private createWinstonLogger(): winston.Logger {
    const transports: winston.transport[] = [];

    // Console transport
    if (this.config.enableConsole) {
      transports.push(
        new winston.transports.Console({
          format: winston.format.combine(
            winston.format.colorize(),
            winston.format.timestamp(),
            winston.format.printf(({ timestamp, level, message, ...meta }) => {
              const context = this.getContext();
              const contextStr = context?.requestId ? `[${context.requestId}]` : '';
              return `${timestamp} ${level}: ${contextStr} ${message} ${
                Object.keys(meta).length ? JSON.stringify(meta) : ''
              }`;
            })
          )
        })
      );
    }

    // File transport with rotation
    if (this.config.enableFile) {
      transports.push(
        new DailyRotateFile({
          filename: this.config.filePath,
          datePattern: 'YYYY-MM-DD',
          maxFiles: this.config.maxFiles,
          maxSize: this.config.maxSize,
          format: winston.format.combine(
            winston.format.timestamp(),
            winston.format.json()
          )
        })
      );
    }

    // Elasticsearch transport
    if (this.config.enableElastic && this.config.elasticUrl) {
      transports.push(
        new ElasticsearchTransport({
          clientOpts: { node: this.config.elasticUrl },
          index: this.config.elasticIndex,
          transformer: (logData: any) => this.transformForElastic(logData)
        })
      );
    }

    return winston.createLogger({
      level: this.config.level,
      format: winston.format.combine(
        winston.format.timestamp(),
        winston.format.errors({ stack: this.config.includeStack }),
        winston.format.json()
      ),
      transports,
      exitOnError: false
    });
  }

  private transformForElastic(logData: any): LogEntry {
    const context = this.getContext();
    return {
      timestamp: logData.timestamp,
      level: logData.level,
      message: logData.message,
      context: context ? this.sanitizeContext(context) : undefined,
      meta: logData.meta,
      error: logData.error
    };
  }

  private sanitizeContext(context: LogContext): LogContext {
    const sanitized = { ...context };
    this.config.sensitiveFields.forEach(field => {
      if (sanitized[field]) {
        sanitized[field] = '[REDACTED]';
      }
    });
    return sanitized;
  }

  private getContext(): LogContext | undefined {
    return contextStorage.getStore();
  }

  public setContext(context: LogContext): void {
    const currentContext = this.getContext();
    const newContext = { ...currentContext, ...context };
    contextStorage.enterWith(newContext);
  }

  public runWithContext<T>(context: LogContext, fn: () => T): T {
    return contextStorage.run(context, fn);
  }

  private log(level: LogLevel, message: string, meta?: Record<string, any>): void {
    const context = this.getContext();
    this.winston.log(level, message, {
      context: context ? this.sanitizeContext(context) : undefined,
      meta: meta || {}
    });
  }

  public error(message: string, error?: Error, meta?: Record<string, any>): void {
    const errorMeta = error ? {
      name: error.name,
      message: error.message,
      stack: this.config.includeStack ? error.stack : undefined,
      code: (error as any).code
    } : undefined;

    this.winston.error(message, {
      context: this.getContext(),
      meta: meta || {},
      error: errorMeta
    });
  }

  public warn(message: string, meta?: Record<string, any>): void {
    this.log('warn', message, meta);
  }

  public info(message: string, meta?: Record<string, any>): void {
    this.log('info', message, meta);
  }

  public debug(message: string, meta?: Record<string, any>): void {
    this.log('debug', message, meta);
  }

  public logRequest(req: any, res: any, duration: number): void {
    this.info('Request completed', {
      method: req.method,
      url: req.url,
      statusCode: res.statusCode,
      duration: `${duration}ms`,
      contentLength: res.get('content-length'),
      userAgent: req.get('user-agent')
    });
  }

  public logError(error: Error, req?: any): void {
    this.error('Unhandled error', error, {
      method: req?.method,
      url: req?.url,
      body: req?.body,
      params: req?.params,
      query: req?.query
    });
  }

  public createChild(context: LogContext): Logger {
    const child = new Logger();
    child.setContext({ ...this.getContext(), ...context });
    return child;
  }
}

export const logger = new Logger();
