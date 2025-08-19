export interface LogContext {
    requestId?: string | undefined;
    userId?: string | undefined;
    sessionId?: string | undefined;
    traceId?: string | undefined;
    method?: string | undefined;
    url?: string | undefined;
    ip?: string | undefined;
    userAgent?: string | undefined;
    [key: string]: any;
  }
  
export interface LogEntry {
    timestamp: string;
    level: string;
    message: string;
    context?: LogContext | undefined ;
    meta?: Record<string, any> | undefined;
    error?: {
      name: string;
      message: string;
      stack?: string;
      code?: string;
    } | undefined;
}


export type LogLevel = 'error' | 'warn' | 'info' | 'debug';
  