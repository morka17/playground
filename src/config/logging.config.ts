import { LogLevel } from "../core/types/logging.types";



export interface LoggingConfig {
    level: LogLevel;
    enableConsole: boolean;
    enableFile: boolean;
    enableElastic: boolean;
    filePath: string;
    maxFiles: number;
    maxSize: string;
    elasticUrl?: string | undefined;
    elasticIndex: string;
    includeStack: boolean;
    sensitiveFields: string[];
}

export const loggingConfig: LoggingConfig = {
    level: (process.env['LOG_LEVEL'] as LogLevel) || 'info',
    enableConsole: process.env['NODE_ENV'] !== 'production',
    enableFile: true,
    enableElastic: process.env['ELASTIC_URL'] ? true : false,
    filePath: process.env['LOG_FILE_PATH'] || './logs/app.log',
    maxFiles: parseInt(process.env['LOG_MAX_FILES'] || '10'),
    maxSize: process.env['LOG_MAX_SIZE'] || '10m',
    elasticUrl: process.env['ELASTIC_URL'],
    elasticIndex: process.env['ELASTIC_INDEX'] || 'api-logs',
    includeStack: process.env['NODE_ENV'] !== 'production',
    sensitiveFields: ['password', 'token', 'authorization', 'secret', 'key']
};