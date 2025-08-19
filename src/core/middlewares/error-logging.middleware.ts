import { Request, Response, NextFunction } from 'express';
import { logger } from '../../utils/utils.logger';

export const errorLoggingMiddleware = (
  error: any,
  req: Request,
  res: Response,
  _next: NextFunction
) => {
  logger.logError(error, req);
  
  // Don't expose internal errors in production
  if (process.env.NODE_ENV === 'production') {
    res.status(error.code ?? 500).json({
      ...error,
      requestId: (req as any).requestId
    });
  } else {
    res.status(error.code ?? 500).json({
      ...error,
      stack: error.stack,
      requestId: (req as any).requestId
    });
  }
};